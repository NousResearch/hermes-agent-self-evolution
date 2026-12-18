//! `evolve` binary for the hermes-evolve workspace (scaffold stub).
//!
//! Prints the version and a help placeholder; the subcommand surface is
//! wired in a later phase of the sync plan.

fn main() {
    println!("evolve {}", env!("CARGO_PKG_VERSION"));
    println!();
    println!("USAGE:");
    println!("    evolve <SUBCOMMAND>    subcommands arrive with the later sync phases");
}
