//! Writes a fresh entities train-state container (the P2-1 recipe,
//! PyTorch's init, zero Adam moments): `entities_init_v1 OUT SEED`.

mtg_kernel::fast_global_allocator!();

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let [_, out, seed] = args.as_slice() else {
        eprintln!("usage: entities_init_v1 OUT SEED");
        std::process::exit(2);
    };
    let seed: u64 = seed.parse().expect("SEED is a u64");
    let bytes = mtg_kernel::expanded_deck_training_v1::e_learner_v1::initial_e_state_v1(seed);
    std::fs::write(out, &bytes).expect("write the container");
    println!("{} bytes", bytes.len());
}
