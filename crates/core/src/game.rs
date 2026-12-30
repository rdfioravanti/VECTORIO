//! Game state: the world the simulation advances each tick.
//!
//! Owns the grid, player, shots, enemies, spawner, and RNG — everything that must
//! be deterministic and headless. The app layer reads this to render and writes
//! input into it; nothing here knows about pixels or sound.

use crate::enemy::{Enemy, Spawner};
use crate::event::GameEvent;
use crate::shot::Shot;
use crate::{Grid, GridConfig, Rng};

/// The player ship. Re-exported here so the app layer can import it from core
/// without reaching into the binary's module tree.
pub use crate::player::Player;

/// The full simulation state for one run.
#[derive(Debug)]
pub struct GameState {
    pub grid: Grid,
    /// The player ship. Owned here so the sim is fully self-contained; the app
    /// layer reads `player.pos`/`facing` for rendering and calls `set_angular_input`.
    pub player: Player,
    pub shots: Vec<Shot>,
    pub enemies: Vec<Enemy>,
    spawner: Spawner,
    rng: Rng,

    /// Current tick of the simulation.
    pub tick: u64,
    /// Score: +1 per enemy destroyed.
    pub score: u32,
    /// Breaches: enemies that reached the hub. Three ends the run.
    pub breaches: u32,
    /// Whether the run is over (three breaches).
    pub game_over: bool,

    /// Set when an enemy collides with the player's cell. The app layer reads this
    /// after `update()` to trigger death effects and restart.
    pub player_dead_flag: bool,

    /// Discrete events emitted since the last drain. The app layer takes these with
    /// [`GameState::drain_events`] each frame to drive audio and visual effects.
    pub events: Vec<GameEvent>,
}

impl GameState {
    /// Start a new run with the default field and a seeded RNG.
    pub fn new(seed: u64) -> Self {
        let grid = Grid::new(GridConfig::default());
        let player = Player::spawn(&grid);
        Self {
            grid,
            player,
            shots: Vec::new(),
            enemies: Vec::new(),
            spawner: Spawner::new(),
            rng: Rng::new(seed),
            tick: 0,
            score: 0,
            breaches: 0,
            game_over: false,
            player_dead_flag: false,
            events: Vec::new(),
        }
    }

    /// Take all pending events, leaving the queue empty.
    ///
    /// The app layer calls this once per frame after `update()`. Taking (rather than
    /// clearing) avoids a borrow conflict and makes the "drain" semantics explicit.
    pub fn drain_events(&mut self) -> Vec<GameEvent> {
        std::mem::take(&mut self.events)
    }

    /// Fire a shot outward from the player's current position.
    ///
    /// Returns true if a shot was created. The shot travels along the player's
    /// current spoke toward the rim.
    pub fn fire(&mut self) -> bool {
        if self.game_over {
            return false;
        }
        let origin = self.player.pos;
        self.shots.push(Shot::new(origin, 1));
        self.events.push(GameEvent::ShotFired);
        true
    }

    /// Advance the simulation by one fixed tick.
    pub fn update(&mut self) {
        if self.game_over {
            return;
        }
        self.tick += 1;

        // Player motion (orbit + hop interpolation). A hop that completes this tick
        // was already announced by `request_hop`; nothing to emit here.
        self.player.update(&self.grid, self.tick);

        // Shot motion and culling.
        for s in &mut self.shots {
            s.update();
        }
        self.shots.retain(|s| !s.is_expired(&self.grid));

        // Enemy motion and breach detection.
        for e in &mut self.enemies {
            e.update();
        }
        let mut remaining = Vec::with_capacity(self.enemies.len());
        for e in self.enemies.drain(..) {
            if e.has_breached(&self.grid) {
                self.breaches += 1;
                self.events.push(GameEvent::Breach);
                if self.breaches >= 3 {
                    self.game_over = true;
                }
            } else {
                remaining.push(e);
            }
        }
        self.enemies = remaining;

        // Spawning.
        if let Some(enemy) = self.spawner.try_spawn(&self.grid, &mut self.rng, self.tick) {
            self.enemies.push(enemy);
        }

        // Collision: shots vs enemies, by cell identity.
        self.resolve_collisions();
    }

    /// Whether the player was destroyed by an enemy collision this tick.
    ///
    /// Checked *after* `update()` so the app layer can react to deaths that happened
    /// during the tick just advanced.
    pub fn player_dead(&self) -> bool {
        self.player_dead_flag
    }

    /// Destroy any enemy sharing a cell with a shot; consume the shot either way.
    ///
    /// Marking pass first, removal second: an enemy hit by several shots must be
    /// removed once and score once, and duplicate indices in a removal list would
    /// shift and delete the wrong entities.
    fn resolve_collisions(&mut self) {
        let mut hit_shots = vec![false; self.shots.len()];
        let mut killed_enemies = vec![false; self.enemies.len()];

        for (si, shot) in self.shots.iter().enumerate() {
            let shot_cell = shot.cell(&self.grid);
            for (ei, enemy) in self.enemies.iter().enumerate() {
                if enemy.cell(&self.grid) == shot_cell {
                    hit_shots[si] = true;
                    killed_enemies[ei] = true;
                }
            }
        }

        // Score once per destroyed enemy, not per hitting shot.
        self.score += killed_enemies.iter().filter(|&&k| k).count() as u32;

        // Emit one event per destroyed enemy, before removal shifts indices.
        for (ei, &killed) in killed_enemies.iter().enumerate() {
            if killed {
                let cell = self.enemies[ei].cell(&self.grid);
                self.events.push(GameEvent::EnemyDown { cell });
            }
        }

        // Remove in reverse order so earlier indices stay valid.
        for ei in (0..self.enemies.len()).rev() {
            if killed_enemies[ei] {
                self.enemies.remove(ei);
            }
        }
        for si in (0..self.shots.len()).rev() {
            if hit_shots[si] {
                self.shots.remove(si);
            }
        }

        // Player vs enemy: an enemy reaching the player's cell destroys the ship.
        let player_cell = self.player.cell(&self.grid);
        if !self.player_dead_flag
            && self.enemies.iter().any(|e| e.cell(&self.grid) == player_cell)
        {
            self.player_dead_flag = true;
            self.events.push(GameEvent::PlayerDead);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Polar;

    #[test]
    fn new_game_starts_clean() {
        let g = GameState::new(42);
        assert_eq!(g.score, 0);
        assert_eq!(g.breaches, 0);
        assert!(!g.game_over);
        assert!(g.shots.is_empty());
        assert!(g.enemies.is_empty());
    }

    #[test]
    fn fire_creates_a_shot() {
        let mut g = GameState::new(1);
        assert!(g.fire());
        assert_eq!(g.shots.len(), 1);
    }

    #[test]
    fn fire_is_rejected_after_game_over() {
        let mut g = GameState::new(1);
        g.game_over = true;
        assert!(!g.fire());
        assert!(g.shots.is_empty());
    }

    #[test]
    fn shots_travel_and_expire() {
        let mut g = GameState::new(2);
        g.fire();
        // Run enough ticks for the shot to cross the field and expire.
        for _ in 0..120 {
            g.update();
        }
        assert!(g.shots.is_empty(), "shot must expire after crossing the field");
    }

    #[test]
    fn enemies_spawn_over_time() {
        let mut g = GameState::new(3);
        for _ in 0..600 {
            g.update();
        }
        assert!(!g.enemies.is_empty(), "enemies must spawn within 10 seconds");
    }

    #[test]
    fn shot_destroys_enemy_and_scores() {
        let mut g = GameState::new(4);
        // Manually place an enemy directly ahead of the player on the same spoke.
        let player_cell = g.player.cell(&g.grid);
        let enemy_radius = g.grid.config().ring_radius(player_cell.ring);
        g.enemies.push(Enemy {
            pos: Polar::new(enemy_radius, g.player.pos.theta),
            spoke: player_cell.spoke,
        });
        // Fire and run a few ticks for the shot to reach the enemy.
        g.fire();
        for _ in 0..30 {
            g.update();
        }
        assert!(g.score > 0, "shot must destroy the enemy and score");
    }

    #[test]
    fn one_enemy_hit_by_two_shots_scores_once_and_removes_once() {
        let mut g = GameState::new(8);
        // Two shots stacked in the same cell as a single enemy: the old code scored
        // twice and removed an innocent second enemy via index shifting.
        let player_cell = g.player.cell(&g.grid);
        let enemy_radius = g.grid.config().ring_radius(player_cell.ring);
        let theta = g.player.pos.theta;
        g.enemies.push(Enemy { pos: Polar::new(enemy_radius, theta), spoke: player_cell.spoke });
        // A second enemy on a different ring of the same spoke — must survive.
        let outer_ring = (player_cell.ring + 1).min(g.grid.config().rings - 1);
        g.enemies.push(Enemy {
            pos: Polar::new(g.grid.config().ring_radius(outer_ring), theta),
            spoke: player_cell.spoke,
        });

        // Fire two shots from the same position (same cell path).
        g.fire();
        g.fire();
        assert_eq!(g.shots.len(), 2);

        for _ in 0..30 {
            g.update();
        }
        assert_eq!(g.score, 1, "one enemy destroyed must score exactly once");
        assert_eq!(g.enemies.len(), 1, "only the hit enemy must be removed");
        assert_eq!(g.shots.len(), 0, "both shots are consumed by the collision");
    }

    #[test]
    fn breach_counts_and_ends_game_at_three() {
        let mut g = GameState::new(5);
        // Place three enemies just inside the hub radius so they breach immediately.
        for _ in 0..3 {
            g.enemies.push(Enemy {
                pos: Polar::new(g.grid.config().hub_radius - 1.0, 0.0),
                spoke: 0,
            });
        }
        g.update();
        assert_eq!(g.breaches, 3);
        assert!(g.game_over, "three breaches must end the run");
    }

    #[test]
    fn game_is_deterministic_for_a_seed() {
        let run = |seed: u64| {
            let mut g = GameState::new(seed);
            for _ in 0..300 {
                g.update();
            }
            (g.score, g.breaches, g.enemies.len(), g.tick)
        };
        assert_eq!(run(77), run(77));
    }

    #[test]
    fn update_is_noop_after_game_over() {
        let mut g = GameState::new(6);
        g.game_over = true;
        let tick_before = g.tick;
        g.update();
        assert_eq!(g.tick, tick_before, "tick must not advance after game over");
    }

    #[test]
    fn enemy_reaching_player_cell_sets_death_flag() {
        let mut g = GameState::new(9);
        // Place an enemy directly on the player's cell.
        let player_cell = g.player.cell(&g.grid);
        g.enemies.push(Enemy {
            pos: g.grid.cell_center(player_cell),
            spoke: player_cell.spoke,
        });
        assert!(!g.player_dead(), "flag must start clear");
        g.update();
        assert!(g.player_dead(), "enemy on the player's cell must kill the ship");
    }

    #[test]
    fn enemy_destroyed_before_reaching_player_does_not_kill() {
        let mut g = GameState::new(10);
        // Enemy one ring outward of the player, shot fired to destroy it first.
        let player_cell = g.player.cell(&g.grid);
        let outer_ring = (player_cell.ring + 1).min(g.grid.config().rings - 1);
        g.enemies.push(Enemy {
            pos: Polar::new(g.grid.config().ring_radius(outer_ring), g.player.pos.theta),
            spoke: player_cell.spoke,
        });
        g.fire();
        for _ in 0..30 {
            g.update();
        }
        assert!(!g.player_dead(), "a destroyed enemy must not kill afterwards");
    }

    #[test]
    fn fire_emits_shot_fired_event() {
        let mut g = GameState::new(1);
        assert!(g.fire());
        let events = g.drain_events();
        assert_eq!(events, vec![GameEvent::ShotFired]);
        assert!(g.events.is_empty(), "drain must empty the queue");
    }

    #[test]
    fn enemy_down_emits_one_event_per_kill() {
        let mut g = GameState::new(4);
        let player_cell = g.player.cell(&g.grid);
        let enemy_radius = g.grid.config().ring_radius(player_cell.ring);
        g.enemies.push(Enemy {
            pos: Polar::new(enemy_radius, g.player.pos.theta),
            spoke: player_cell.spoke,
        });
        g.fire();
        for _ in 0..30 {
            g.update();
        }
        let events = g.drain_events();
        let downs: Vec<_> = events.iter().filter(|e| matches!(e, GameEvent::EnemyDown { .. })).collect();
        assert_eq!(downs.len(), 1, "exactly one EnemyDown event per kill");
    }

    #[test]
    fn breach_emits_event_per_breach() {
        let mut g = GameState::new(5);
        for _ in 0..3 {
            g.enemies.push(Enemy {
                pos: Polar::new(g.grid.config().hub_radius - 1.0, 0.0),
                spoke: 0,
            });
        }
        g.update();
        let events = g.drain_events();
        let breaches: Vec<_> = events.iter().filter(|e| **e == GameEvent::Breach).collect();
        assert_eq!(breaches.len(), 3, "three breaches must emit three events");
    }

    #[test]
    fn player_death_emits_event_once() {
        let mut g = GameState::new(9);
        let player_cell = g.player.cell(&g.grid);
        g.enemies.push(Enemy {
            pos: g.grid.cell_center(player_cell),
            spoke: player_cell.spoke,
        });
        g.update();
        // Update again: the flag is already set, must not re-emit.
        g.update();
        let events = g.drain_events();
        let deaths: Vec<_> = events.iter().filter(|e| **e == GameEvent::PlayerDead).collect();
        assert_eq!(deaths.len(), 1, "PlayerDead must be emitted exactly once");
    }

    #[test]
    fn drain_events_returns_and_clears() {
        let mut g = GameState::new(1);
        g.fire();
        g.fire();
        let events = g.drain_events();
        assert_eq!(events.len(), 2);
        assert!(g.events.is_empty());
        assert!(g.drain_events().is_empty(), "second drain must be empty");
    }
}