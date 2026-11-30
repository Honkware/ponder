use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};
use std::io::{self, BufWriter, Read, Write};
use std::ops::ControlFlow;

use pgn_reader::{Outcome, RawComment, RawTag, Reader, SanPlus, Visitor};
use serde::{Deserialize, Serialize};
use shakmaty::uci::UciMove;
use shakmaty::{Chess, Color, KnownOutcome, Position};

const STANDARD_START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GameRecord {
    pub game_id: String,
    pub month: String,
    pub white: String,
    pub black: String,
    pub white_elo: i32,
    pub black_elo: i32,
    pub tc_base: i32,
    pub tc_inc: i32,
    pub result: String,
    pub termination: String,
    pub moves: Vec<String>,
    pub clocks_after: Vec<f32>,
    pub venue: String,
    pub is_verified_human: bool,
}

#[derive(Debug, Clone)]
pub struct ScanConfig {
    pub month: Option<String>,
    pub min_plies: usize,
    pub per_stratum_limit: Option<usize>,
    pub max_games: Option<usize>,
    pub max_scanned_games: Option<u64>,
    pub seed: u64,
}

impl Default for ScanConfig {
    fn default() -> Self {
        Self {
            month: None,
            min_plies: 16,
            per_stratum_limit: None,
            max_games: None,
            max_scanned_games: None,
            seed: 42,
        }
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize)]
pub struct ScanStats {
    pub games_seen: u64,
    pub games_valid: u64,
    pub games_emitted: u64,
    pub rejected_headers: u64,
    pub rejected_moves_or_clocks: u64,
    pub skipped_by_reservoir: u64,
}

pub type StratumKey = (&'static str, &'static str);

pub fn speed_bucket(tc_base: i32, tc_inc: i32) -> &'static str {
    let est = tc_base.saturating_add(tc_inc.saturating_mul(40));
    if est < 180 {
        "bullet"
    } else if est < 480 {
        "blitz"
    } else if est < 1500 {
        if tc_base == 600 && tc_inc == 0 {
            "rapid_10_0"
        } else if tc_base == 900 && tc_inc == 10 {
            "rapid_15_10"
        } else {
            "rapid_other"
        }
    } else {
        "classical"
    }
}

pub fn elo_bucket(white_elo: i32, black_elo: i32) -> &'static str {
    let avg = (white_elo + black_elo) / 2;
    if avg < 600 {
        "lt_600"
    } else if avg < 1000 {
        "600_1000"
    } else if avg < 1200 {
        "1000_1200"
    } else if avg < 1400 {
        "1200_1400"
    } else if avg < 1600 {
        "1400_1600"
    } else if avg < 1800 {
        "1600_1800"
    } else if avg < 2000 {
        "1800_2000"
    } else if avg < 2200 {
        "2000_2200"
    } else if avg < 2400 {
        "2200_2400"
    } else if avg < 2600 {
        "2400_2600"
    } else if avg < 3200 {
        "2600_3200"
    } else {
        "3200_plus"
    }
}

pub fn game_hash(seed: u64, game_id: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325 ^ seed;
    for &b in game_id.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    // SplitMix64 finalizer for uniform bit dispersion across short game IDs.
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d049bb133111eb);
    h ^ (h >> 31)
}

pub fn parse_clk_seconds(comment: &str) -> Option<f32> {
    let start = comment.find("[%clk ")?;
    let after = &comment[start + 6..];
    let end = after.find(']')?;
    let token = after[..end].trim();

    let mut parts = token.split(':');
    let hours: u32 = parts.next()?.parse().ok()?;
    let minutes: u32 = parts.next()?.parse().ok()?;
    let seconds: f64 = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    if minutes >= 60 || !seconds.is_finite() || seconds < 0.0 || seconds >= 60.0 {
        return None;
    }

    let total = (hours as f64) * 3600.0 + (minutes as f64) * 60.0 + seconds;
    Some(total as f32)
}

pub fn parse_time_control(raw: &str) -> Option<(i32, i32)> {
    let trimmed = raw.trim();
    let (base_str, inc_str) = trimmed.split_once('+')?;
    let base: i32 = base_str.parse().ok()?;
    let inc: i32 = inc_str.parse().ok()?;
    if base < 0 || inc < 0 || (base == 0 && inc == 0) {
        return None;
    }
    Some((base, inc))
}

pub fn extract_game_id(site: &str) -> Option<String> {
    let trimmed = site.trim();
    let without_query = trimmed.split(&['?', '#'][..]).next().unwrap_or(trimmed);
    let cleaned = without_query.trim_end_matches('/');
    let tail = cleaned.rsplit('/').next()?.trim();
    if tail.is_empty() || tail == "?" || tail.chars().any(char::is_whitespace) {
        return None;
    }
    Some(tail.to_string())
}

pub fn normalize_termination(raw: Option<&str>) -> &'static str {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("normal") => "normal",
        Some("time forfeit") | Some("time_forfeit") => "time_forfeit",
        Some("abandoned") => "abandoned",
        _ => "other",
    }
}

pub fn is_rated_event(event: &str) -> bool {
    let lower = event.to_ascii_lowercase();
    lower.contains("rated") && !lower.contains("unrated") && !lower.contains("casual")
}

pub fn month_from_utc_date(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let mut parts = trimmed.split('.');
    let year = parts.next()?;
    let month = parts.next()?;
    if year.len() != 4 || !year.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let m_num: u32 = month.parse().ok()?;
    if !(1..=12).contains(&m_num) || month.len() != 2 {
        return None;
    }
    Some(format!("{year}-{month}"))
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct ReservoirEntry {
    priority: u64,
    game_id: String,
    json_line: Box<str>,
}

impl Ord for ReservoirEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap by (priority, game_id) so peek() returns the worst kept entry.
        self.priority
            .cmp(&other.priority)
            .then_with(|| self.game_id.cmp(&other.game_id))
    }
}

impl PartialOrd for ReservoirEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Default)]
struct RawHeaders {
    event: Option<String>,
    site: Option<String>,
    utc_date: Option<String>,
    white: Option<String>,
    black: Option<String>,
    white_elo: Option<i32>,
    black_elo: Option<i32>,
    tc: Option<(i32, i32)>,
    result: Option<String>,
    termination: Option<String>,
}

struct ValidatedHeaders {
    game_id: String,
    month: String,
    white: String,
    black: String,
    white_elo: i32,
    black_elo: i32,
    tc_base: i32,
    tc_inc: i32,
    result: String,
    termination: &'static str,
    stratum: StratumKey,
    priority: u64,
}

struct MovetextState {
    headers: ValidatedHeaders,
    pos: Chess,
    moves: Vec<String>,
    clocks_after: Vec<f32>,
}

enum GameOutcome {
    Accepted {
        record: GameRecord,
        stratum: StratumKey,
        priority: u64,
    },
    RejectedHeaders,
    RejectedMovetext,
    SkippedReservoir,
}

struct ScanVisitor<'a> {
    config: &'a ScanConfig,
    reservoir_caps: &'a BTreeMap<StratumKey, u64>,
}

impl<'a> ScanVisitor<'a> {
    fn new(config: &'a ScanConfig, reservoir_caps: &'a BTreeMap<StratumKey, u64>) -> Self {
        Self {
            config,
            reservoir_caps,
        }
    }
}

impl Visitor for ScanVisitor<'_> {
    type Tags = RawHeaders;
    type Movetext = MovetextState;
    type Output = GameOutcome;

    fn begin_tags(&mut self) -> ControlFlow<Self::Output, Self::Tags> {
        ControlFlow::Continue(RawHeaders::default())
    }

    fn tag(
        &mut self,
        tags: &mut Self::Tags,
        name: &[u8],
        value: RawTag<'_>,
    ) -> ControlFlow<Self::Output> {
        let val = value.decode_utf8_lossy();
        let trimmed = val.trim();
        match name {
            b"Event" => {
                if !is_rated_event(trimmed) {
                    return ControlFlow::Break(GameOutcome::RejectedHeaders);
                }
                tags.event = Some(trimmed.to_string());
            }
            b"Variant" => {
                if !trimmed.eq_ignore_ascii_case("standard") {
                    return ControlFlow::Break(GameOutcome::RejectedHeaders);
                }
            }
            b"SetUp" => {
                if trimmed == "1" {
                    return ControlFlow::Break(GameOutcome::RejectedHeaders);
                }
            }
            b"FEN" => {
                if trimmed != STANDARD_START_FEN {
                    return ControlFlow::Break(GameOutcome::RejectedHeaders);
                }
            }
            b"WhiteTitle" | b"BlackTitle" => {
                if trimmed.eq_ignore_ascii_case("bot") {
                    return ControlFlow::Break(GameOutcome::RejectedHeaders);
                }
            }
            b"Site" => {
                tags.site = Some(trimmed.to_string());
            }
            b"UTCDate" => {
                tags.utc_date = Some(trimmed.to_string());
            }
            b"White" => {
                if trimmed.is_empty() || trimmed == "?" {
                    return ControlFlow::Break(GameOutcome::RejectedHeaders);
                }
                tags.white = Some(trimmed.to_string());
            }
            b"Black" => {
                if trimmed.is_empty() || trimmed == "?" {
                    return ControlFlow::Break(GameOutcome::RejectedHeaders);
                }
                tags.black = Some(trimmed.to_string());
            }
            b"WhiteElo" => match trimmed.parse::<i32>() {
                Ok(elo) if elo > 0 => tags.white_elo = Some(elo),
                _ => return ControlFlow::Break(GameOutcome::RejectedHeaders),
            },
            b"BlackElo" => match trimmed.parse::<i32>() {
                Ok(elo) if elo > 0 => tags.black_elo = Some(elo),
                _ => return ControlFlow::Break(GameOutcome::RejectedHeaders),
            },
            b"TimeControl" => match parse_time_control(trimmed) {
                Some(tc) => tags.tc = Some(tc),
                None => return ControlFlow::Break(GameOutcome::RejectedHeaders),
            },
            b"Result" => match trimmed {
                "1-0" | "0-1" | "1/2-1/2" => tags.result = Some(trimmed.to_string()),
                _ => return ControlFlow::Break(GameOutcome::RejectedHeaders),
            },
            b"Termination" => {
                tags.termination = Some(trimmed.to_string());
            }
            _ => {}
        }
        ControlFlow::Continue(())
    }

    fn begin_movetext(&mut self, tags: Self::Tags) -> ControlFlow<Self::Output, Self::Movetext> {
        if tags.event.is_none() {
            return ControlFlow::Break(GameOutcome::RejectedHeaders);
        }
        let Some(site) = tags.site.as_deref() else {
            return ControlFlow::Break(GameOutcome::RejectedHeaders);
        };
        let Some(game_id) = extract_game_id(site) else {
            return ControlFlow::Break(GameOutcome::RejectedHeaders);
        };
        let month = match &self.config.month {
            Some(m) => m.clone(),
            None => match tags.utc_date.as_deref().and_then(month_from_utc_date) {
                Some(m) => m,
                None => return ControlFlow::Break(GameOutcome::RejectedHeaders),
            },
        };
        let (Some(white), Some(black)) = (tags.white, tags.black) else {
            return ControlFlow::Break(GameOutcome::RejectedHeaders);
        };
        let (Some(white_elo), Some(black_elo)) = (tags.white_elo, tags.black_elo) else {
            return ControlFlow::Break(GameOutcome::RejectedHeaders);
        };
        let Some((tc_base, tc_inc)) = tags.tc else {
            return ControlFlow::Break(GameOutcome::RejectedHeaders);
        };
        let Some(result) = tags.result else {
            return ControlFlow::Break(GameOutcome::RejectedHeaders);
        };

        let stratum = (
            speed_bucket(tc_base, tc_inc),
            elo_bucket(white_elo, black_elo),
        );
        let priority = game_hash(self.config.seed, &game_id);

        if let Some(limit) = self.config.per_stratum_limit {
            if limit == 0 {
                return ControlFlow::Break(GameOutcome::SkippedReservoir);
            }
            if let Some(&worst_kept) = self.reservoir_caps.get(&stratum) {
                if priority >= worst_kept {
                    return ControlFlow::Break(GameOutcome::SkippedReservoir);
                }
            }
        }

        let headers = ValidatedHeaders {
            game_id,
            month,
            white,
            black,
            white_elo,
            black_elo,
            tc_base,
            tc_inc,
            result,
            termination: normalize_termination(tags.termination.as_deref()),
            stratum,
            priority,
        };

        ControlFlow::Continue(MovetextState {
            headers,
            pos: Chess::default(),
            moves: Vec::with_capacity(64),
            clocks_after: Vec::with_capacity(64),
        })
    }

    fn san(
        &mut self,
        movetext: &mut Self::Movetext,
        san_plus: SanPlus,
    ) -> ControlFlow<Self::Output> {
        if movetext.clocks_after.len() != movetext.moves.len() {
            return ControlFlow::Break(GameOutcome::RejectedMovetext);
        }
        let Ok(mv) = san_plus.san.to_move(&movetext.pos) else {
            return ControlFlow::Break(GameOutcome::RejectedMovetext);
        };
        let uci = UciMove::from_standard(mv).to_string();
        movetext.pos.play_unchecked(mv);
        movetext.moves.push(uci);
        ControlFlow::Continue(())
    }

    fn comment(
        &mut self,
        movetext: &mut Self::Movetext,
        comment: RawComment<'_>,
    ) -> ControlFlow<Self::Output> {
        if movetext.clocks_after.len() + 1 == movetext.moves.len() {
            if let Ok(text) = std::str::from_utf8(comment.as_bytes()) {
                if let Some(secs) = parse_clk_seconds(text) {
                    movetext.clocks_after.push(secs);
                }
            }
        }
        ControlFlow::Continue(())
    }

    fn outcome(
        &mut self,
        movetext: &mut Self::Movetext,
        outcome: Outcome,
    ) -> ControlFlow<Self::Output> {
        let matches_header = match outcome {
            Outcome::Known(KnownOutcome::Decisive {
                winner: Color::White,
            }) => movetext.headers.result == "1-0",
            Outcome::Known(KnownOutcome::Decisive {
                winner: Color::Black,
            }) => movetext.headers.result == "0-1",
            Outcome::Known(KnownOutcome::Draw) => movetext.headers.result == "1/2-1/2",
            Outcome::Unknown => false,
        };
        if !matches_header {
            return ControlFlow::Break(GameOutcome::RejectedMovetext);
        }
        ControlFlow::Continue(())
    }

    fn end_game(&mut self, movetext: Self::Movetext) -> Self::Output {
        if movetext.moves.len() < self.config.min_plies
            || movetext.moves.len() != movetext.clocks_after.len()
        {
            return GameOutcome::RejectedMovetext;
        }
        let h = movetext.headers;
        let record = GameRecord {
            game_id: h.game_id,
            month: h.month,
            white: h.white,
            black: h.black,
            white_elo: h.white_elo,
            black_elo: h.black_elo,
            tc_base: h.tc_base,
            tc_inc: h.tc_inc,
            result: h.result,
            termination: h.termination.to_string(),
            moves: movetext.moves,
            clocks_after: movetext.clocks_after,
            venue: "lichess".to_string(),
            is_verified_human: true,
        };
        GameOutcome::Accepted {
            record,
            stratum: h.stratum,
            priority: h.priority,
        }
    }
}

pub fn scan_reader<R: Read, W: Write>(
    reader: R,
    writer: W,
    config: &ScanConfig,
) -> io::Result<ScanStats> {
    let mut pgn_reader = Reader::new(reader);
    let mut out = BufWriter::new(writer);
    let mut stats = ScanStats::default();

    let mut reservoirs: BTreeMap<StratumKey, BinaryHeap<ReservoirEntry>> = BTreeMap::new();
    let mut reservoir_caps: BTreeMap<StratumKey, u64> = BTreeMap::new();
    let mut total_kept: usize = 0;

    loop {
        if let Some(max_seen) = config.max_scanned_games {
            if stats.games_seen >= max_seen {
                break;
            }
        }
        if let Some(max_games) = config.max_games {
            if config.per_stratum_limit.is_none() && stats.games_emitted >= max_games as u64 {
                break;
            }
            if config.per_stratum_limit.is_some() && total_kept >= max_games {
                break;
            }
        }

        let mut visitor = ScanVisitor::new(config, &reservoir_caps);
        let Some(outcome) = pgn_reader.read_game(&mut visitor)? else {
            break;
        };
        stats.games_seen += 1;

        match outcome {
            GameOutcome::RejectedHeaders => {
                stats.rejected_headers += 1;
            }
            GameOutcome::RejectedMovetext => {
                stats.rejected_moves_or_clocks += 1;
            }
            GameOutcome::SkippedReservoir => {
                stats.skipped_by_reservoir += 1;
            }
            GameOutcome::Accepted {
                record,
                stratum,
                priority,
            } => {
                stats.games_valid += 1;
                if let Some(limit) = config.per_stratum_limit {
                    if limit == 0 {
                        continue;
                    }
                    let json_line = serde_json::to_string(&record)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                        .into_boxed_str();
                    let entry = ReservoirEntry {
                        priority,
                        game_id: record.game_id,
                        json_line,
                    };
                    let heap = reservoirs.entry(stratum).or_default();
                    if heap.len() < limit {
                        heap.push(entry);
                        total_kept += 1;
                    } else if let Some(top) = heap.peek() {
                        if entry < *top {
                            heap.pop();
                            heap.push(entry);
                        }
                    }
                    if heap.len() == limit {
                        if let Some(top) = heap.peek() {
                            reservoir_caps.insert(stratum, top.priority);
                        }
                    }
                } else {
                    serde_json::to_writer(&mut out, &record)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    out.write_all(b"\n")?;
                    stats.games_emitted += 1;
                }
            }
        }
    }

    if config.per_stratum_limit.is_some() {
        let cap = config.max_games.unwrap_or(usize::MAX);
        'emit: for heap in reservoirs.into_values() {
            let mut entries: Vec<ReservoirEntry> = heap.into_vec();
            entries.sort();
            for entry in entries {
                if stats.games_emitted >= cap as u64 {
                    break 'emit;
                }
                out.write_all(entry.json_line.as_bytes())?;
                out.write_all(b"\n")?;
                stats.games_emitted += 1;
            }
        }
    }

    out.flush()?;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_clk_whole_subsecond_and_scramble() {
        assert_eq!(parse_clk_seconds("{ [%clk 0:03:00] }"), Some(180.0));
        assert_eq!(
            parse_clk_seconds("{ [%eval 0.25] [%clk 0:00:09.4] }"),
            Some(9.4)
        );
        assert_eq!(parse_clk_seconds("[%clk 0:00:00.1]"), Some(0.1));
        assert_eq!(parse_clk_seconds("[%clk 0:00:00]"), Some(0.0));
        assert_eq!(parse_clk_seconds("[%clk 1:30:05.25]"), Some(5405.25));
        assert_eq!(parse_clk_seconds("{ [%eval 0.42] }"), None);
        assert_eq!(parse_clk_seconds("[%clk 0:60:00]"), None);
        assert_eq!(parse_clk_seconds("[%clk 0:01:60.0]"), None);
        assert_eq!(parse_clk_seconds("[%clk 0:01:-1.0]"), None);
    }

    #[test]
    fn speed_and_elo_bucketing_matches_schema() {
        assert_eq!(speed_bucket(60, 0), "bullet");
        assert_eq!(speed_bucket(30, 0), "bullet");
        assert_eq!(speed_bucket(120, 1), "bullet");
        assert_eq!(speed_bucket(180, 0), "blitz");
        assert_eq!(speed_bucket(180, 2), "blitz");
        assert_eq!(speed_bucket(300, 3), "blitz");
        assert_eq!(speed_bucket(600, 0), "rapid_10_0");
        assert_eq!(speed_bucket(900, 10), "rapid_15_10");
        assert_eq!(speed_bucket(600, 5), "rapid_other");
        assert_eq!(speed_bucket(1800, 0), "classical");
        assert_eq!(speed_bucket(1800, 30), "classical");

        assert_eq!(elo_bucket(500, 550), "lt_600");
        assert_eq!(elo_bucket(800, 900), "600_1000");
        assert_eq!(elo_bucket(1500, 1550), "1400_1600");
        assert_eq!(elo_bucket(2400, 2500), "2400_2600");
        assert_eq!(elo_bucket(2700, 2800), "2600_3200");
        assert_eq!(elo_bucket(3250, 3300), "3200_plus");
    }

    #[test]
    fn converts_castling_and_promotion_to_standard_uci_and_keeps_scramble() {
        let pgn = r#"[Event "Rated Bullet game"]
[Site "https://lichess.org/castl001"]
[Date "2026.09.12"]
[White "alice"]
[Black "bob"]
[Result "1-0"]
[UTCDate "2026.09.12"]
[WhiteElo "1750"]
[BlackElo "1720"]
[TimeControl "60+0"]
[Termination "Normal"]

1. e4 { [%clk 0:01:00] } 1... e5 { [%clk 0:01:00] }
2. Nf3 { [%clk 0:00:59.2] } 2... Nc6 { [%clk 0:00:58.7] }
3. Bc4 { [%clk 0:00:57.1] } 3... Bc5 { [%clk 0:00:56.0] }
4. O-O { [%clk 0:00:29.5] } 4... Nf6 { [%clk 0:00:28.0] }
5. d4 { [%clk 0:00:15.3] } 5... exd4 { [%clk 0:00:14.1] }
6. e5 { [%clk 0:00:08.4] } 6... d5 { [%clk 0:00:07.2] }
7. exf6 { [%clk 0:00:04.5] } 7... dxc4 { [%clk 0:00:03.1] }
8. fxg7 { [%clk 0:00:01.9] } 8... Rg8 { [%clk 0:00:00.8] }
9. Re1+ { [%clk 0:00:00.5] } 9... Be7 { [%clk 0:00:00.3] }
10. Bg5 { [%clk 0:00:00.2] } 10... Rxg7 { [%clk 0:00:00.1] } 1-0
"#;

        let promo_pgn = r#"[Event "Rated Blitz game"]
[Site "https://lichess.org/promo002"]
[White "carol"]
[Black "dave"]
[Result "1-0"]
[UTCDate "2026.09.12"]
[WhiteElo "1900"]
[BlackElo "1880"]
[TimeControl "180+2"]
[Termination "Normal"]

1. e4 { [%clk 0:03:00] } 1... d5 { [%clk 0:03:00] }
2. exd5 { [%clk 0:02:59] } 2... c6 { [%clk 0:02:58] }
3. dxc6 { [%clk 0:02:57] } 3... Nf6 { [%clk 0:02:56] }
4. cxb7 { [%clk 0:02:55] } 4... Nbd7 { [%clk 0:02:54] }
5. bxa8=Q { [%clk 0:02:52] } 5... e6 { [%clk 0:02:51] } 1-0
"#;

        let combined = format!("{pgn}\n{promo_pgn}");
        let cfg = ScanConfig {
            month: Some("2026-09".to_string()),
            min_plies: 10,
            per_stratum_limit: None,
            max_games: None,
            max_scanned_games: None,
            seed: 7,
        };
        let mut buf = Vec::new();
        let stats = scan_reader(combined.as_bytes(), &mut buf, &cfg).unwrap();
        assert_eq!(stats.games_seen, 2);
        assert_eq!(stats.games_emitted, 2);

        let lines: Vec<&str> = std::str::from_utf8(&buf).unwrap().lines().collect();
        let g1: GameRecord = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(g1.game_id, "castl001");
        assert_eq!(g1.moves[6], "e1g1");
        assert!((g1.clocks_after[19] - 0.1).abs() < 1e-4);
        assert_eq!(g1.moves.len(), g1.clocks_after.len());
        assert_eq!(g1.venue, "lichess");
        assert!(g1.is_verified_human);

        let g2: GameRecord = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(g2.game_id, "promo002");
        assert_eq!(g2.moves[8], "b7a8q");
    }

    #[test]
    fn rejects_bot_unrated_variant_missing_clocks_and_short_games() {
        let pgn = r#"[Event "Rated Blitz game"]
[Site "https://lichess.org/botgame1"]
[White "maia1"]
[Black "human1"]
[WhiteTitle "BOT"]
[Result "1-0"]
[WhiteElo "2100"]
[BlackElo "2100"]
[TimeControl "180+0"]
[Termination "Normal"]

1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 2. Nf3 { [%clk 0:02:59] } 2... Nc6 { [%clk 0:02:58] } 1-0

[Event "Casual Blitz game"]
[Site "https://lichess.org/casual01"]
[White "u1"]
[Black "u2"]
[Result "1-0"]
[WhiteElo "1600"]
[BlackElo "1600"]
[TimeControl "180+0"]
[Termination "Normal"]

1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 2. Nf3 { [%clk 0:02:59] } 2... Nc6 { [%clk 0:02:58] } 1-0

[Event "Rated Chess960 game"]
[Site "https://lichess.org/c960game"]
[Variant "Chess960"]
[White "u1"]
[Black "u2"]
[Result "1-0"]
[WhiteElo "1600"]
[BlackElo "1600"]
[TimeControl "180+0"]
[Termination "Normal"]

1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 2. Nf3 { [%clk 0:02:59] } 2... Nc6 { [%clk 0:02:58] } 1-0

[Event "Rated Blitz game"]
[Site "https://lichess.org/noclk001"]
[White "u1"]
[Black "u2"]
[Result "1-0"]
[WhiteElo "1600"]
[BlackElo "1600"]
[TimeControl "180+0"]
[Termination "Normal"]

1. e4 { [%clk 0:03:00] } 1... e5 2. Nf3 { [%clk 0:02:59] } 2... Nc6 { [%clk 0:02:58] } 1-0

[Event "Rated Blitz game"]
[Site "https://lichess.org/short001"]
[White "u1"]
[Black "u2"]
[Result "1-0"]
[WhiteElo "1600"]
[BlackElo "1600"]
[TimeControl "180+0"]
[Termination "Normal"]

1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 1-0

[Event "Rated Blitz game"]
[Site "https://lichess.org/valid001"]
[White "u1"]
[Black "u2"]
[Result "0-1"]
[WhiteElo "1600"]
[BlackElo "1620"]
[TimeControl "180+2"]
[Termination "Time forfeit"]

1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 2. Nf3 { [%clk 0:02:59] } 2... Nc6 { [%clk 0:02:58] } 0-1
"#;

        let cfg = ScanConfig {
            month: Some("2026-09".to_string()),
            min_plies: 4,
            per_stratum_limit: None,
            max_games: None,
            max_scanned_games: None,
            seed: 42,
        };
        let mut buf = Vec::new();
        let stats = scan_reader(pgn.as_bytes(), &mut buf, &cfg).unwrap();
        assert_eq!(stats.games_seen, 6);
        assert_eq!(stats.games_emitted, 1);
        assert_eq!(stats.rejected_headers, 3);
        assert_eq!(stats.rejected_moves_or_clocks, 2);

        let line = std::str::from_utf8(&buf).unwrap().trim();
        let g: GameRecord = serde_json::from_str(line).unwrap();
        assert_eq!(g.game_id, "valid001");
        assert_eq!(g.termination, "time_forfeit");
        assert_eq!(g.result, "0-1");
    }

    #[test]
    fn deterministic_stratified_reservoir_caps_per_stratum() {
        let mut corpus = String::new();
        for i in 0..8 {
            corpus.push_str(&format!(
                "[Event \"Rated Blitz game\"]\n\
                 [Site \"https://lichess.org/blz{i:05}\"]\n\
                 [White \"w{i}\"]\n\
                 [Black \"b{i}\"]\n\
                 [Result \"1-0\"]\n\
                 [WhiteElo \"1650\"]\n\
                 [BlackElo \"1640\"]\n\
                 [TimeControl \"180+2\"]\n\
                 [Termination \"Normal\"]\n\n\
                 1. e4 {{ [%clk 0:03:00] }} 1... e5 {{ [%clk 0:03:00] }} \
                 2. Nf3 {{ [%clk 0:02:58] }} 2... Nc6 {{ [%clk 0:02:57] }} 1-0\n\n"
            ));
        }

        let cfg = ScanConfig {
            month: Some("2026-09".to_string()),
            min_plies: 4,
            per_stratum_limit: Some(3),
            max_games: None,
            max_scanned_games: None,
            seed: 123,
        };

        let mut buf_a = Vec::new();
        let stats_a = scan_reader(corpus.as_bytes(), &mut buf_a, &cfg).unwrap();
        let mut buf_b = Vec::new();
        let stats_b = scan_reader(corpus.as_bytes(), &mut buf_b, &cfg).unwrap();

        assert_eq!(stats_a.games_emitted, 3);
        assert_eq!(stats_b.games_emitted, 3);
        assert_eq!(buf_a, buf_b);

        let cfg_capped = ScanConfig {
            month: Some("2026-09".to_string()),
            min_plies: 4,
            per_stratum_limit: None,
            max_games: Some(2),
            max_scanned_games: None,
            seed: 123,
        };
        let mut buf_cap = Vec::new();
        let stats_cap = scan_reader(corpus.as_bytes(), &mut buf_cap, &cfg_capped).unwrap();
        assert_eq!(stats_cap.games_emitted, 2);
        assert_eq!(stats_cap.games_seen, 2);
    }

    #[test]
    fn rejects_black_bot_and_handles_queenside_castle_and_underpromotion() {
        let pgn = r#"[Event "Rated Rapid game"]
[Site "https://lichess.org/blbot001"]
[White "human_w"]
[Black "stockfish_bot"]
[BlackTitle "BOT"]
[Result "0-1"]
[WhiteElo "2500"]
[BlackElo "2900"]
[TimeControl "600+0"]
[Termination "Normal"]

1. e4 { [%clk 0:10:00] } 1... e5 { [%clk 0:10:00] } 2. Nf3 { [%clk 0:09:55] } 2... Nc6 { [%clk 0:09:54] } 0-1

[Event "Rated Rapid game"]
[Site "https://lichess.org/qcast002"]
[White "alice"]
[Black "bob"]
[Result "1-0"]
[WhiteElo "2050"]
[BlackElo "2020"]
[TimeControl "600+0"]
[Termination "Normal"]

1. d4 { [%clk 0:10:00] } 1... d5 { [%clk 0:10:00] }
2. Nc3 { [%clk 0:09:58] } 2... Nc6 { [%clk 0:09:57] }
3. Bf4 { [%clk 0:09:55] } 3... Bf5 { [%clk 0:09:54] }
4. Qd2 { [%clk 0:09:50] } 4... Qd7 { [%clk 0:09:49] }
5. O-O-O { [%clk 0:09:45] } 5... O-O-O { [%clk 0:09:44] } 1-0

[Event "Rated Classical game"]
[Site "https://lichess.org/uprom003"]
[White "carol"]
[Black "dave"]
[Result "1-0"]
[WhiteElo "2100"]
[BlackElo "2090"]
[TimeControl "1800+0"]
[Termination "Normal"]

1. e4 { [%clk 0:30:00] } 1... d5 { [%clk 0:30:00] }
2. exd5 { [%clk 0:29:50] } 2... c6 { [%clk 0:29:40] }
3. dxc6 { [%clk 0:29:30] } 3... Nf6 { [%clk 0:29:20] }
4. cxb7 { [%clk 0:29:10] } 4... Nbd7 { [%clk 0:29:00] }
5. bxa8=N { [%clk 0:28:50] } 5... e6 { [%clk 0:28:40] } 1-0
"#;

        let cfg = ScanConfig {
            month: Some("2026-10".to_string()),
            min_plies: 4,
            per_stratum_limit: None,
            max_games: None,
            max_scanned_games: None,
            seed: 42,
        };
        let mut buf = Vec::new();
        let stats = scan_reader(pgn.as_bytes(), &mut buf, &cfg).unwrap();
        assert_eq!(stats.games_seen, 3);
        assert_eq!(stats.rejected_headers, 1);
        assert_eq!(stats.games_emitted, 2);

        let lines: Vec<&str> = std::str::from_utf8(&buf).unwrap().lines().collect();
        let g1: GameRecord = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(g1.game_id, "qcast002");
        assert_eq!(g1.moves[8], "e1c1");
        assert_eq!(g1.moves[9], "e8c8");

        let g2: GameRecord = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(g2.game_id, "uprom003");
        assert_eq!(g2.moves[8], "b7a8n");
    }
}
