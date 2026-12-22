//! Unified multicall HILANG 2.0 toolchain binary (`hilang`) dispatching all 54
//! core and domain tools via `argv[0]` symlink basename or `hilang <tool> [args...]`.

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() {
    // Must execute BEFORE any argument parsing so `hibuild`'s Linux namespace +
    // seccomp sandbox self-reexec handles sandboxed child processes directly.
    hi_build::sandbox::maybe_run_sandbox_child();

    // Configure Rayon worker threads with a 32 MiB stack (matching deep CORE/MIR
    // recursive traversals) and run CLI dispatch on a 32 MiB stack thread so
    // `hic`/`hitest`/`hibuild` never overflow default 2 MiB worker stacks.
    let _ = rayon::ThreadPoolBuilder::new()
        .thread_name(|i| format!("hilang-rayon-{i}"))
        .stack_size(32 * 1024 * 1024)
        .build_global();

    let code = std::thread::Builder::new()
        .name("hilang-main".to_owned())
        .stack_size(32 * 1024 * 1024)
        .spawn(hi_cli::run_process)
        .map_or_else(|_| hi_cli::run_process(), |h| h.join().unwrap_or(4));
    std::process::exit(code);
}
