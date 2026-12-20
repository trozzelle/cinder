mod client;
mod hardware;
mod top;

use std::env;
use std::process;

fn print_usage() {
    println!(
        "\
USAGE:
  cinder-tui <SUBCOMMAND> [OPTIONS]

SUBCOMMANDS:
  top       Live terminal monitor for Cinder servers, routers, and GPUs

OPTIONS:
  -h, --help      Print help information
  -V, --version   Print version information
"
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let Some(cmd) = args.get(1).map(String::as_str) else {
        print_usage();
        process::exit(0);
    };

    match cmd {
        "top" => process::exit(top::runner::run(&args[2..])),
        "-h" | "--help" | "help" => {
            print_usage();
        }
        "-V" | "--version" | "version" => {
            println!("cinder-tui {}", env!("CARGO_PKG_VERSION"));
        }
        other => {
            eprintln!("cinder-tui: unknown subcommand '{other}'");
            print_usage();
            process::exit(2);
        }
    }
}
