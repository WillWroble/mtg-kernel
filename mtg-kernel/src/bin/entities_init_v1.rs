//! The entities learner's tools:
//! - `entities_init_v1 init OUT SEED [RECIPE]`: a fresh train-state
//!   container (RECIPE `p2`, the default, or `p2-capped`: no leaf dropout,
//!   logits capped at 10; PyTorch's init, zero Adam moments);
//! - `entities_init_v1 sources ROOT SEED`: the comparison's two fresh
//!   sources (`e_learner_v1::fresh_sources_v1`) as JSON
//!   `{"net8": source, "entities": source}`;
//! - `entities_init_v1 xsources ROOT SEED`: as `sources`, with the x-graph
//!   learner (`x_learner_v1::fresh_sources_v1`, its container made by the
//!   GPU server at `MTG_XGRAPH_SERVER`) in place of the entities net:
//!   `{"net8": source, "xgraph": source}`;
//! - `entities_init_v1 parity TRAJECTORY OUT ROWS [RECIPE]`: the PyTorch
//!   model's parity fixture (`e_learner_v1::parity_dump_v1`, init seed 1);
//! - `entities_init_v1 smoke ROOT ROUNDS`: the engineering smoke run
//!   (`e_learner_v1::smoke_v1`), printing each update's receipt.

use mtg_kernel::expanded_deck_training_v1::{e_learner_v1, x_learner_v1};

mtg_kernel::fast_global_allocator!();

/// The recipe named by an optional argument (`p2` when absent).
fn recipe_v1(recipe: &[&str]) -> Result<mtg_kernel::entities_net_v1::ConfigV1, String> {
    mtg_kernel::entities_graph_v1::recipe_config_v1(recipe.first().copied().unwrap_or("p2"))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["init", out, seed, recipe @ ..] if recipe.len() <= 1 => seed
            .parse::<u64>()
            .map_err(|e| e.to_string())
            .and_then(|seed| Ok((seed, recipe_v1(recipe)?)))
            .and_then(|(seed, config)| {
                std::fs::write(out, e_learner_v1::initial_e_state_with_v1(config, seed)).map_err(|e| e.to_string())
            }),
        ["sources", root, seed] => seed.parse::<u64>().map_err(|e| e.to_string()).and_then(|seed| {
            let (net8, entities) = e_learner_v1::fresh_sources_v1(std::path::Path::new(root), seed)?;
            println!("{}", serde_json::json!({"net8": net8, "entities": entities}));
            Ok(())
        }),
        ["xsources", root, seed] => seed.parse::<u64>().map_err(|e| e.to_string()).and_then(|seed| {
            let (net8, xgraph) = x_learner_v1::fresh_sources_v1(std::path::Path::new(root), seed)?;
            println!("{}", serde_json::json!({"net8": net8, "xgraph": xgraph}));
            Ok(())
        }),
        ["parity", trajectory, out, rows, recipe @ ..] if recipe.len() <= 1 => {
            rows.parse::<usize>().map_err(|e| e.to_string()).and_then(|rows| {
                let config = recipe_v1(recipe)?;
                e_learner_v1::parity_dump_v1(std::path::Path::new(trajectory), std::path::Path::new(out), rows, 1, config)
            })
        }
        ["smoke", root, rounds] => rounds.parse::<u64>().map_err(|e| e.to_string()).and_then(|rounds| {
            for receipt in e_learner_v1::smoke_v1(std::path::Path::new(root), rounds)? {
                println!("{receipt}");
            }
            Ok(())
        }),
        _ => Err("usage: entities_init_v1 init OUT SEED [RECIPE] | sources ROOT SEED | xsources ROOT SEED | parity TRAJECTORY OUT ROWS [RECIPE] | smoke ROOT ROUNDS".into()),
    };
    if let Err(error) = result {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
