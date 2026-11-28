//! The entities learner's tools:
//! - `entities_init_v1 init OUT SEED`: a fresh train-state container (the
//!   P2-1 recipe, PyTorch's init, zero Adam moments);
//! - `entities_init_v1 sources ROOT SEED`: the comparison's two fresh
//!   sources (`e_learner_v1::fresh_sources_v1`) as JSON
//!   `{"net8": source, "entities": source}`;
//! - `entities_init_v1 parity TRAJECTORY OUT ROWS`: the PyTorch model's
//!   parity fixture (`e_learner_v1::parity_dump_v1`, init seed 1);
//! - `entities_init_v1 smoke ROOT ROUNDS`: the engineering smoke run
//!   (`e_learner_v1::smoke_v1`), printing each update's receipt.

use mtg_kernel::expanded_deck_training_v1::e_learner_v1;

mtg_kernel::fast_global_allocator!();

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["init", out, seed] => seed
            .parse::<u64>()
            .map_err(|e| e.to_string())
            .and_then(|seed| std::fs::write(out, e_learner_v1::initial_e_state_v1(seed)).map_err(|e| e.to_string())),
        ["sources", root, seed] => seed.parse::<u64>().map_err(|e| e.to_string()).and_then(|seed| {
            let (net8, entities) = e_learner_v1::fresh_sources_v1(std::path::Path::new(root), seed)?;
            println!("{}", serde_json::json!({"net8": net8, "entities": entities}));
            Ok(())
        }),
        ["parity", trajectory, out, rows] => rows.parse::<usize>().map_err(|e| e.to_string()).and_then(|rows| {
            e_learner_v1::parity_dump_v1(std::path::Path::new(trajectory), std::path::Path::new(out), rows, 1)
        }),
        ["smoke", root, rounds] => rounds.parse::<u64>().map_err(|e| e.to_string()).and_then(|rounds| {
            for receipt in e_learner_v1::smoke_v1(std::path::Path::new(root), rounds)? {
                println!("{receipt}");
            }
            Ok(())
        }),
        _ => Err("usage: entities_init_v1 init OUT SEED | sources ROOT SEED | parity TRAJECTORY OUT ROWS | smoke ROOT ROUNDS".into()),
    };
    if let Err(error) = result {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
