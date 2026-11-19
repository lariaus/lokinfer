fn main() {
    // Writes to a closed stdout (`prof-lokinfer ls | head`) end the process quietly. SIGPIPE stays ignored (Rust's
    // default) so a dead engine's pipe is an error message, not a silent kill.
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let msg = info.payload().downcast_ref::<String>().map(String::as_str)
            .or_else(|| info.payload().downcast_ref::<&str>().copied()).unwrap_or("");
        if msg.contains("failed printing to stdout") {
            std::process::exit(0);
        }
        default(info);
    }));
    let argv: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(prof_lokinfer::cli::main(argv));
}
