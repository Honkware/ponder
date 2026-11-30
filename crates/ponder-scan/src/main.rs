use std::fs::File;
use std::io::{self, BufReader};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use ponder_scan::{scan_reader, ScanConfig};

#[derive(Debug, Parser)]
#[command(
    name = "ponder-scan",
    version,
    about = "Stream Lichess PGN games with clock annotations into ponder GameRecord JSONL"
)]
struct Cli {
    /// Input PGN path, or '-' / omitted to read from stdin.
    input: Option<PathBuf>,

    /// Month tag (YYYY-MM) written into each emitted GameRecord.
    #[arg(long)]
    month: Option<String>,

    /// Minimum number of plies required to keep a game.
    #[arg(long, default_value_t = 16)]
    min_plies: usize,

    /// Maximum games kept per (speed, elo_bin) stratum using deterministic hash reservoir.
    #[arg(long)]
    per_stratum_limit: Option<usize>,

    /// Optional cap on total games emitted (stops scanning early once reached).
    #[arg(long)]
    max_games: Option<usize>,

    /// Optional cap on total input games scanned (useful with --per-stratum-limit).
    #[arg(long)]
    max_scanned_games: Option<u64>,

    /// Deterministic seed for game_id hashing in stratified sampling.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Emit scan statistics JSON to stderr upon completion.
    #[arg(long)]
    stats_stderr: bool,
}

fn run(cli: Cli) -> io::Result<()> {
    let config = ScanConfig {
        month: cli.month,
        min_plies: cli.min_plies,
        per_stratum_limit: cli.per_stratum_limit,
        max_games: cli.max_games,
        max_scanned_games: cli.max_scanned_games,
        seed: cli.seed,
    };

    let stdout = io::stdout();
    let out_lock = stdout.lock();

    let stats = match cli.input {
        Some(path) if path.as_os_str() != "-" => {
            let file = File::open(&path)?;
            scan_reader(BufReader::new(file), out_lock, &config)?
        }
        _ => {
            let stdin = io::stdin();
            scan_reader(stdin.lock(), out_lock, &config)?
        }
    };

    if cli.stats_stderr {
        let json = serde_json::to_string(&stats)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        eprintln!("{json}");
    }

    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) if err.kind() == io::ErrorKind::BrokenPipe => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("ponder-scan error: {err}");
            ExitCode::FAILURE
        }
    }
}
