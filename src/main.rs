//! `vectorio` — binary entry point.
//!
//! Increment 2: the polar playfield renders in a window, and the player orbits and
//! hops between rings. Controls are listed in [`app`].
//!
//! Passing `--snapshot <path>` renders one frame headlessly to a PNG and exits without
//! opening a window — used to verify rendering from a test or CI, where no display exists.

mod app;
mod snapshot;

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if let Some(pos) = args.iter().position(|a| a == "--snapshot") {
        let path = args
            .get(pos + 1)
            .map(|s| s.as_str())
            .unwrap_or("vectorio_snapshot.png");

        match snapshot::dump_frame(path, 1000, 750) {
            Ok(()) => eprintln!("wrote {path}"),
            Err(e) => {
                eprintln!("snapshot failed: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    eprintln!("VECTORIO — increment 3");
    eprintln!("  arrows/WASD : orbit and hop between rings");
    eprintln!("  space       : fire outward along your spoke");
    eprintln!("  escape      : quit");
    app::run();
}