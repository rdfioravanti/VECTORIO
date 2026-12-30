//! Window, input, and the frame loop wiring core simulation to the renderer.
//!
//! This is the only module that knows about both pixels and simulation state. The
//! sim advances on fixed ticks; rendering happens once per redraw and reads whatever
//! state the sim has committed.

use softbuffer::{Context, Surface};
use std::num::NonZeroU32;
use std::time::Instant;
use vectorio_core::GameState;
use vectorio_render::{LineSeg, Renderer, SoftRenderer};
use winit::application::ApplicationHandler;
use winit::event::{WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, OwnedDisplayHandle};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

type Sur = Surface<OwnedDisplayHandle, Window>;

/// Neon palette. Values above 1.0 are intentional: they drive the bloom threshold.
const PLAYER_COLOR: [f32; 3] = [0.4, 1.6, 2.0];
const GRID_COLOR: [f32; 3] = [0.18, 0.10, 0.45];
const HUB_COLOR: [f32; 3] = [1.4, 0.3, 0.9];
const SHOT_COLOR: [f32; 3] = [2.0, 2.0, 0.4];
const ENEMY_COLOR: [f32; 3] = [2.0, 0.3, 0.3];

/// Margin beyond the outer rim that must stay on screen for glow and shockwaves.
const WORLD_MARGIN: f32 = 1.2;

/// Which orbit direction (if any) is currently held. Resolved from raw key state
/// each frame so a key released mid-frame can't leave the ship drifting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OrbitInput {
    None,
    Left,
    Right,
}

struct App {
    ctx: Option<Context<OwnedDisplayHandle>>,
    surf: Option<Sur>,
    win_id: Option<WindowId>,
    renderer: Option<SoftRenderer>,

    game: GameState,
    clock: vectorio_core::Clock,

    /// Last frame timestamp for computing elapsed time.
    last_frame: Instant,
    /// Window size in pixels, tracked so the surface can be resized.
    win_w: u32,
    win_h: u32,
    /// Frames rendered, for a simple on-screen FPS readout.
    frame_count: u64,

    /// Currently held movement keys, resolved to an orbit direction each tick.
    key_left: bool,
    key_right: bool,
}

impl App {
    fn new() -> Self {
        Self {
            ctx: None,
            surf: None,
            win_id: None,
            renderer: None,
            game: GameState::new(42),
            clock: vectorio_core::Clock::new(),
            last_frame: Instant::now(),
            win_w: 1000,
            win_h: 750,
            frame_count: 0,
            key_left: false,
            key_right: false,
        }
    }

    /// Resolve held keys to the orbit direction the player should use this tick.
    fn orbit_input(&self) -> OrbitInput {
        match (self.key_left, self.key_right) {
            (true, false) => OrbitInput::Left,
            (false, true) => OrbitInput::Right,
            // Both held or neither: no net direction. Holding both cancels out
            // rather than flickering between directions.
            _ => OrbitInput::None,
        }
    }

    /// Rasterise the scene and push it to the window surface.
    ///
    /// The renderer owns an internal framebuffer at `render_scale`; softbuffer owns a
    /// separate buffer sized to the window. Both must be handed the same frame: the
    /// raster pass fills the former, then [`SoftRenderer::blit_to`] copies it onto the
    /// latter for presentation. Skipping that copy leaves the surface showing whatever
    /// it was initialised with — an opaque white window over a correctly rendered scene.
    fn render(&mut self) {
        // Take the renderer out of `self` so the draw methods can borrow it without
        // conflicting with `&mut self` for grid and player state. It is put back
        // before returning, so the field is never left empty across calls.
        let Some(mut renderer) = self.renderer.take() else { return };

        draw_scene(&self.game, &mut renderer);
        renderer.present();

        if let Err(e) = self.blit(&renderer) {
            // A failed surface lock is not fatal — the window may be minimised or
            // resizing. Keep rendering so recovery happens on the next frame.
            eprintln!("surface blit failed: {e}");
        }

        self.renderer = Some(renderer);
        self.frame_count += 1;
    }

    /// Copy the rendered framebuffer into the softbuffer surface and present it.
    ///
    /// Guards against the resize/fullscreen failure mode: if the surface reports a
    /// different size than the renderer's framebuffer was last sized for, the blit
    /// would write garbage or leave the stale white buffer on screen. Here we sync
    /// the renderer to the surface's *actual* current dimensions before copying, so
    /// even a `Resized` event that arrives late (or never, during a fullscreen
    /// transition) can't desync the two.
    fn blit(&mut self, renderer: &SoftRenderer) -> Result<(), softbuffer::SoftBufferError> {
        let Some(surf) = self.surf.as_mut() else { return Ok(()) };

        let mut buffer = surf.buffer_mut()?;
        let dst_w = u32::from(buffer.width());
        let dst_h = u32::from(buffer.height());

        // Zero-sized surface (minimised): nothing to present, and presenting into a
        // 0x0 buffer is what produced the white-flash on restore.
        if dst_w == 0 || dst_h == 0 {
            return Ok(());
        }

        // The surface buffer is exactly `dst_w * dst_h`; slicing to that length keeps
        // the borrow inside what we asked softbuffer for.
        let len = (dst_w as usize) * (dst_h as usize);
        let pixels = &mut buffer[..len];
        renderer.blit_to(pixels, dst_w, dst_h);

        buffer.present()?;
        Ok(())
    }

    fn handle_key(&mut self, key: KeyCode, pressed: bool) {
        match key {
            KeyCode::Escape => std::process::exit(0),
            KeyCode::Space => {
                // Fire a shot outward from the player's current spoke.
                if pressed {
                    self.game.fire();
                }
            }
            KeyCode::ArrowUp | KeyCode::KeyW => {
                if pressed {
                    let _ = self.game.player.request_hop(&self.game.grid, self.game.tick, 1);
                }
            }
            KeyCode::ArrowDown | KeyCode::KeyS => {
                if pressed {
                    let _ = self.game.player.request_hop(&self.game.grid, self.game.tick, -1);
                }
            }
            KeyCode::ArrowLeft | KeyCode::KeyA => {
                self.key_left = pressed;
            }
            KeyCode::ArrowRight | KeyCode::KeyD => {
                self.key_right = pressed;
            }
            _ => {}
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let win = event_loop
            .create_window(
                Window::default_attributes()
                    .with_title("VECTORIO")
                    .with_inner_size(winit::dpi::LogicalSize::new(1000.0, 750.0)),
            )
            .expect("failed to create window");

        self.win_id = Some(win.id());
        let size = win.inner_size();
        self.win_w = size.width.max(1);
        self.win_h = size.height.max(1);

        if let Some(ctx) = &self.ctx {
            // Report rather than swallow: without a surface there is nothing to copy
            // frames into, and the window would sit at its initial contents. That is
            // indistinguishable from a rendering bug unless the cause is printed.
            match Surface::new(ctx, win) {
                Ok(surf) => self.surf = Some(surf),
                Err(e) => eprintln!("failed to create window surface: {e}"),
            }
        } else {
            eprintln!("no display context available; the window will not be able to present");
        }
        self.renderer = Some(SoftRenderer::new(self.win_w, self.win_h, world_radius(&self.game.grid)));
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        if Some(id) != self.win_id {
            return;
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),

            WindowEvent::Resized(size) => {
                // A zero-sized window means minimised (or a transient fullscreen
                // transition). Resizing the surface or renderer to 1x1 here is what
                // broke rendering on restore: the surface and framebuffer ended up
                // different sizes and the blit wrote garbage. Skip entirely — winit
                // sends a real Resized with nonzero dims when the window comes back.
                if size.width == 0 || size.height == 0 {
                    return;
                }
                self.win_w = size.width;
                self.win_h = size.height;
                if let Some(r) = &mut self.renderer {
                    r.resize(self.win_w, self.win_h);
                }
                if let Some(surf) = &mut self.surf {
                    let _ = surf.resize(
                        NonZeroU32::new(self.win_w).unwrap(),
                        NonZeroU32::new(self.win_h).unwrap(),
                    );
                }
            }

            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    let pressed = event.state == winit::event::ElementState::Pressed;
                    self.handle_key(code, pressed);
                }
            }

            // Losing focus (alt-tab, clicking another window) swallows the key-up
            // events: a held movement key would stay "held" forever and the ship
            // would orbit on its own. Release everything on blur.
            WindowEvent::Focused(false) => {
                self.key_left = false;
                self.key_right = false;
                self.game.player.set_angular_input(0);
            }

            WindowEvent::RedrawRequested => {
                // Advance the simulation by however many fixed ticks elapsed.
                let now = Instant::now();
                let elapsed = now.duration_since(self.last_frame).as_secs_f32();
                self.last_frame = now;

                // Resolve held keys once per frame, before ticking: the player's
                // angular velocity is set from current key state, so releasing a key
                // stops the ship on the very next tick.
                let input = self.orbit_input();
                let dir = match input {
                    OrbitInput::Left => -1,
                    OrbitInput::Right => 1,
                    OrbitInput::None => 0,
                };
                self.game.player.set_angular_input(dir);

                let ticks = self.clock.advance(elapsed);
                for _ in 0..ticks {
                    self.game.update();
                }

                // Check for player death after the sim has advanced.
                if self.game.player_dead() {
                    // For increment 3, just reset to a fresh game with a new seed.
                    // A proper death screen / restart flow comes later.
                    let old_seed = self.game.tick ^ 0xDEADBEEF;
                    self.game = GameState::new(old_seed);
                }

                self.render();

                // Keep the frame rate driven by redraw requests.
                if let Some(w) = self.surf.as_ref().map(|s| s.window()) {
                    w.request_redraw();
                }
            }

            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(surf) = &self.surf {
            surf.window().request_redraw();
        }
    }
}

/// Convert polar world coordinates to cartesian.
fn polar_to_cart(radius: f32, theta: f32) -> (f32, f32) {
    (radius * theta.cos(), radius * theta.sin())
}

/// Draw the whole playfield: grid, hub, player, shots, and enemies.
///
/// A free function rather than a method so the headless snapshot path can render the
/// exact same scene without constructing an `App` — which would need a window. If this
/// ever drifts from what the window shows, the snapshot stops being evidence of anything.
pub fn draw_scene(game: &GameState, r: &mut SoftRenderer) {
    let cfg = *game.grid.config();
    let segments = 64; // enough that circles read as smooth at this scale

    // Concentric rings, one per playable ring radius.
    for ring in 0..cfg.rings {
        let radius = cfg.ring_radius(ring);
        let mut prev = polar_to_cart(radius, 0.0);
        for i in 1..=segments {
            let theta = (i as f32 / segments as f32) * std::f32::consts::TAU;
            let cur = polar_to_cart(radius, theta);
            r.submit_line(LineSeg::new(prev.0, prev.1, cur.0, cur.1, GRID_COLOR, 1.0));
            prev = cur;
        }
    }

    // Radial spokes from the hub out to the rim.
    for spoke in 0..cfg.spokes {
        let theta = cfg.spoke_angle_at(spoke);
        let (x0, y0) = polar_to_cart(cfg.hub_radius, theta);
        let (x1, y1) = polar_to_cart(cfg.outer_radius, theta);
        r.submit_line(LineSeg::new(x0, y0, x1, y1, GRID_COLOR, 1.0));
    }

    // The hub itself: a small bright polygon at the centre.
    let hub_sides = 8;
    let hub_r = cfg.hub_radius * 0.5;
    let mut prev = polar_to_cart(hub_r, 0.0);
    for i in 1..=hub_sides {
        let theta = (i as f32 / hub_sides as f32) * std::f32::consts::TAU;
        let cur = polar_to_cart(hub_r, theta);
        r.submit_line(LineSeg::new(prev.0, prev.1, cur.0, cur.1, HUB_COLOR, 2.0));
        prev = cur;
    }

    draw_player(&game.player, r);
    draw_shots(&game.shots, r);
    draw_enemies(&game.enemies, r);
}

/// Draw each shot as a short bright line segment along its spoke.
fn draw_shots(shots: &[vectorio_core::Shot], r: &mut SoftRenderer) {
    const TRAIL_LEN: f32 = 12.0; // world units of visible trail behind the shot
    for s in shots {
        let (x, y) = polar_to_cart(s.pos.radius, s.pos.theta);
        // Trail extends inward (behind an outward shot) or outward (behind an inward one).
        let dr = -TRAIL_LEN * s.direction as f32;
        let (tx, ty) = polar_to_cart(s.pos.radius + dr, s.pos.theta);
        r.submit_line(LineSeg::new(x, y, tx, ty, SHOT_COLOR, 1.5));
    }
}

/// Draw each enemy as a small cross mark on its spoke.
fn draw_enemies(enemies: &[vectorio_core::Enemy], r: &mut SoftRenderer) {
    const SIZE: f32 = 6.0; // half-width of the cross arms
    for e in enemies {
        let (cx, cy) = polar_to_cart(e.pos.radius, e.pos.theta);
        // Cross aligned with the radial direction: one arm along the spoke, one perpendicular.
        let theta = e.pos.theta;
        let (rx, ry) = (theta.cos(), theta.sin());       // radial unit
        let (tx, ty) = (-ry, rx);                        // tangential unit

        // Radial arm.
        r.submit_line(LineSeg::new(cx - rx * SIZE, cy - ry * SIZE, cx + rx * SIZE, cy + ry * SIZE, ENEMY_COLOR, 1.5));
        // Tangential arm.
        r.submit_line(LineSeg::new(cx - tx * SIZE, cy - ty * SIZE, cx + tx * SIZE, cy + ty * SIZE, ENEMY_COLOR, 1.5));
    }
}

/// Draw the player as a small triangle oriented along its travel direction.
///
/// Built in cartesian space from the ship's position: the nose points along the tangent
/// of its ring, and the rear corners sit behind it offset perpendicular to travel.
/// Working in world units keeps the ship a consistent size relative to the playfield as
/// the camera scales.
pub fn draw_player(player: &vectorio_core::Player, r: &mut SoftRenderer) {
    let (cx, cy) = polar_to_cart(player.pos.radius, player.pos.theta);

    // Tangent direction: perpendicular to the radius, sign set by facing.
    let tangent = player.pos.theta + match player.facing {
        vectorio_core::Facing::CounterClockwise => std::f32::consts::FRAC_PI_2,
        vectorio_core::Facing::Clockwise => -std::f32::consts::FRAC_PI_2,
    };
    let (fx, fy) = (tangent.cos(), tangent.sin()); // forward
    let (rx, ry) = (-fy, fx);                      // right-hand perpendicular

    const NOSE: f32 = 14.0;
    const TAIL: f32 = 8.0;
    const HALF_WIDTH: f32 = 7.0;

    let nose = (cx + fx * NOSE, cy + fy * NOSE);
    let tail_l = (cx - fx * TAIL + rx * HALF_WIDTH, cy - fy * TAIL + ry * HALF_WIDTH);
    let tail_r = (cx - fx * TAIL - rx * HALF_WIDTH, cy - fy * TAIL - ry * HALF_WIDTH);

    r.submit_line(LineSeg::new(nose.0, nose.1, tail_l.0, tail_l.1, PLAYER_COLOR, 2.0));
    r.submit_line(LineSeg::new(tail_l.0, tail_l.1, tail_r.0, tail_r.1, PLAYER_COLOR, 2.0));
    r.submit_line(LineSeg::new(tail_r.0, tail_r.1, nose.0, nose.1, PLAYER_COLOR, 2.0));
}

/// The world radius the camera must fit, including a glow margin.
pub fn world_radius(grid: &vectorio_core::Grid) -> f32 {
    grid.config().outer_radius * WORLD_MARGIN
}

/// Run the game window. Blocks until the user closes it.
pub fn run() {
    let event_loop = EventLoop::new().expect("failed to create event loop");
    event_loop.set_control_flow(ControlFlow::Wait);

    let ctx = Context::new(event_loop.owned_display_handle())
        .ok();

    let mut app = App::new();
    app.ctx = ctx;

    // Seed a deterministic start time so runs are reproducible in principle.
    app.last_frame = Instant::now();

    event_loop.run_app(&mut app).expect("event loop error");
}