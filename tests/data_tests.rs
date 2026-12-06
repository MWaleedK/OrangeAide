use orange_aide::data::create_input_target_sequences;
use std::path::Path;
#[test]
fn input_target_are_shifted_by_one() {
    let token_ids: Vec<u32> = vec![10, 20, 30, 40, 50];

    let (inputs, targets): (Vec<Vec<u32>>, Vec<Vec<u32>>) =
        create_input_target_sequences(&token_ids, 3);

    assert_eq!(inputs[0], vec![10, 20, 30]);
    assert_eq!(targets[0], vec![20, 30, 40]);

    assert_eq!(inputs[1], vec![20, 30, 40]);
    assert_eq!(targets[1], vec![30, 40, 50]);
}

#[test]
fn batch_has_correct_size() {
    let token_ids: Vec<u32> =
        vec![10, 20, 30, 40, 50, 60];

    let result =
        orange_aide::data::create_batch(
            &token_ids,
            3,
            2,
            0,
        );

    let (inputs, targets) =
        result.expect("Batch should have been created");

    assert_eq!(inputs.len(), 2);
    assert_eq!(targets.len(), 2);
}

#[test]
fn batch_contains_shifted_sequences() {
    let token_ids: Vec<u32> =
        vec![10, 20, 30, 40, 50, 60];

    let result =
        orange_aide::data::create_batch(
            &token_ids,
            3,
            2,
            0,
        );

    let (inputs, targets) =
        result.expect("Batch should have been created");

    assert_eq!(inputs[0], vec![10, 20, 30]);
    assert_eq!(targets[0], vec![20, 30, 40]);

    assert_eq!(inputs[1], vec![20, 30, 40]);
    assert_eq!(targets[1], vec![30, 40, 50]);
}

#[test]
fn batch_can_start_at_different_position() {
    let token_ids: Vec<u32> =
        vec![10, 20, 30, 40, 50, 60];

    let result =
        orange_aide::data::create_batch(
            &token_ids,
            3,
            2,
            1,
        );

    let (inputs, targets) =
        result.expect("Batch should have been created");

    assert_eq!(inputs[0], vec![20, 30, 40]);
    assert_eq!(targets[0], vec![30, 40, 50]);

    assert_eq!(inputs[1], vec![30, 40, 50]);
    assert_eq!(targets[1], vec![40, 50, 60]);
}

#[test]
fn batch_to_tensors_has_correct_shapes() {
    use candle_core::Device;

    let inputs: Vec<Vec<u32>> =
        vec![
            vec![10, 20, 30],
            vec![20, 30, 40],
        ];

    let targets: Vec<Vec<u32>> =
        vec![
            vec![20, 30, 40],
            vec![30, 40, 50],
        ];

    let device: Device = Device::Cpu;

    let (input_tensor, target_tensor) =
        orange_aide::data::batch_to_tensors(
            &inputs,
            &targets,
            &device,
        )
        .expect("Failed to create tensors");

    assert_eq!(input_tensor.dims(), &[2, 3]);
    assert_eq!(target_tensor.dims(), &[2, 3]);
}

#[test]
fn batch_to_tensors_preserves_values() {
    use candle_core::Device;

    let inputs: Vec<Vec<u32>> =
        vec![
            vec![10, 20, 30],
            vec![20, 30, 40],
        ];

    let targets: Vec<Vec<u32>> =
        vec![
            vec![20, 30, 40],
            vec![30, 40, 50],
        ];

    let device: Device = Device::Cpu;

    let (input_tensor, target_tensor) =
        orange_aide::data::batch_to_tensors(
            &inputs,
            &targets,
            &device,
        )
        .expect("Failed to create tensors");

    let input_values: Vec<Vec<u32>> =
        input_tensor.to_vec2().expect("Failed to read input tensor");

    let target_values: Vec<Vec<u32>> =
        target_tensor.to_vec2().expect("Failed to read target tensor");

    assert_eq!(input_values, inputs);
    assert_eq!(target_values, targets);
}


#[test]
fn batch_returns_none_when_not_enough_tokens() {
    let token_ids: Vec<u32> =
        vec![10, 20, 30, 40];

    let result =
        orange_aide::data::create_batch(
            &token_ids,
            3,
            2,
            0,
        );

    assert!(result.is_none());
}

#[test]
fn input_and_target_have_same_length() {
    let token_ids: Vec<u32> = vec![1, 2, 3, 4, 5, 6];

    let (inputs, targets): (Vec<Vec<u32>>, Vec<Vec<u32>>) =
        create_input_target_sequences(&token_ids, 4);

    assert_eq!(inputs.len(), targets.len());

    for i in 0..inputs.len() {
        assert_eq!(inputs[i].len(), targets[i].len());
    }
}

#[test]
fn text_file_can_be_loaded() {
    let path: &Path = Path::new("data/corpus.txt");

    let text: String = orange_aide::data::load_file(path)
        .expect("Failed to load text file");

    assert!(!text.trim().is_empty());
}

#[test]
fn sequence_too_short_produces_no_sequences() {
    let token_ids: Vec<u32> = vec![1, 2, 3];

    let (inputs, targets): (Vec<Vec<u32>>, Vec<Vec<u32>>) =
        create_input_target_sequences(&token_ids, 3);

    assert!(inputs.is_empty());
    assert!(targets.is_empty());
}

#[test]
fn batch_tensors_are_valid_for_training() -> anyhow::Result<()> {
    use candle_core::{Device, Tensor};

    use orange_aide::data::batch_to_tensors;

    let device: Device =
        Device::Cpu;

    let input_sequences: Vec<Vec<u32>> =
        vec![
            vec![1, 2, 3, 4],
            vec![5, 6, 7, 8],
        ];

    let target_sequences: Vec<Vec<u32>> =
        vec![
            vec![2, 3, 4, 5],
            vec![6, 7, 8, 9],
        ];

    let (inputs, targets): (Tensor, Tensor) =
        batch_to_tensors(
            &input_sequences,
            &target_sequences,
            &device,
        )?;

    assert_eq!(
        inputs.dims(),
        &[2, 4]
    );

    assert_eq!(
        targets.dims(),
        &[2, 4]
    );

    assert_eq!(
        inputs.to_vec2::<u32>()?,
        vec![
            vec![1, 2, 3, 4],
            vec![5, 6, 7, 8],
        ]
    );

    assert_eq!(
        targets.to_vec2::<u32>()?,
        vec![
            vec![2, 3, 4, 5],
            vec![6, 7, 8, 9],
        ]
    );

    Ok(())
}


#[test]
fn create_batch_returns_correct_input_target_pairs()
    -> anyhow::Result<()>{
    use orange_aide::data::create_batch;

    let token_ids: Vec<u32> =
        vec![
            10, 11, 12, 13, 14, 15, 16, 17
        ];

    let sequence_length: usize =
        3;

    let batch_size: usize =
        2;

    let start_index: usize =
        0;

    let batch =
        create_batch(
            &token_ids,
            sequence_length,
            batch_size,
            start_index,
        );

    assert!(
        batch.is_some(),
        "Expected a batch to be created"
    );

    let (
        inputs,
        targets,
    ) =
        batch.unwrap();

    assert_eq!(
        inputs.len(),
        2
    );

    assert_eq!(
        targets.len(),
        2
    );

    assert_eq!(
        inputs[0],
        vec![10, 11, 12]
    );

    assert_eq!(
        targets[0],
        vec![11, 12, 13]
    );

    assert_eq!(
        inputs[1],
        vec![11, 12, 13]
    );

    assert_eq!(
        targets[1],
        vec![12, 13, 14]
    );

    Ok(())
}

#[test]
fn create_batch_returns_none_when_not_enough_tokens()
    -> anyhow::Result<()>
{
    use orange_aide::data::create_batch;

    let token_ids: Vec<u32> =
        vec![1, 2, 3, 4];

    let result =
        create_batch(
            &token_ids,
            3,
            2,
            0,
        );

    assert!(
        result.is_none(),
        "Batch should not be created when insufficient tokens exist"
    );

    Ok(())
}

#[test]
fn split_tokens_preserves_order_and_separates_validation() {
    use orange_aide::data::split_tokens;

    let token_ids: Vec<u32> = (0..100).collect();

    let (training_tokens, validation_tokens) =
        split_tokens(&token_ids, 0.2).expect("Split should succeed");

    assert_eq!(training_tokens.len(), 80);
    assert_eq!(validation_tokens.len(), 20);

    assert_eq!(training_tokens, (0..80).collect::<Vec<u32>>());
    assert_eq!(validation_tokens, (80..100).collect::<Vec<u32>>());

    assert!(
        training_tokens
            .iter()
            .all(|token| !validation_tokens.contains(token)),
        "Training and validation tokens must not overlap"
    );
}

#[test]
fn split_tokens_rejects_invalid_validation_fraction() {
    use orange_aide::data::split_tokens;

    let token_ids: Vec<u32> = (0..10).collect();

    assert!(split_tokens(&token_ids, 0.0).is_err());
    assert!(split_tokens(&token_ids, 1.0).is_err());
    assert!(split_tokens(&token_ids, -0.1).is_err());
    assert!(split_tokens(&token_ids, 1.1).is_err());
    assert!(split_tokens(&token_ids, f64::NAN).is_err());
}

#[test]
fn split_tokens_rejects_empty_or_too_small_input() {
    use orange_aide::data::split_tokens;

    let empty: Vec<u32> = Vec::new();
    assert!(split_tokens(&empty, 0.2).is_err());

    let short: Vec<u32> = vec![42];
    assert!(split_tokens(&short, 0.2).is_err());
}
fn make_temp_dir(name: &str) -> std::path::PathBuf {
    let dir: std::path::PathBuf = std::env::temp_dir().join(format!(
        "orange_aide_{}_{}",
        name,
        std::process::id()
    ));

    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    dir
}

#[test]
fn list_text_files_returns_only_txt_files_sorted_by_name() {
    let dir = make_temp_dir("list_text_files");

    std::fs::write(dir.join("b.txt"), "second").unwrap();
    std::fs::write(dir.join("a.txt"), "first").unwrap();
    std::fs::write(dir.join("notes.md"), "ignored").unwrap();
    std::fs::write(dir.join("C.TXT"), "uppercase extension").unwrap();

    let files = orange_aide::data::list_text_files(&dir).unwrap();

    let names: Vec<String> = files
        .iter()
        .map(|path| path.file_name().unwrap().to_string_lossy().to_string())
        .collect();

    assert_eq!(names, vec!["C.TXT", "a.txt", "b.txt"]);

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn load_directory_joins_all_txt_files_in_sorted_order() {
    let dir = make_temp_dir("load_directory");

    std::fs::write(dir.join("b.txt"), "second book").unwrap();
    std::fs::write(dir.join("a.txt"), "first book").unwrap();
    std::fs::write(dir.join("ignored.csv"), "not text").unwrap();

    let text: String = orange_aide::data::load_directory(&dir).unwrap();

    assert_eq!(text, "first book\n\nsecond book");

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn load_directory_skips_empty_files() {
    let dir = make_temp_dir("load_directory_empty_file");

    std::fs::write(dir.join("a.txt"), "real text").unwrap();
    std::fs::write(dir.join("b.txt"), "   \n  ").unwrap();

    let text: String = orange_aide::data::load_directory(&dir).unwrap();

    assert_eq!(text, "real text");

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn load_directory_rejects_directory_without_text_files() {
    let dir = make_temp_dir("load_directory_no_text");

    std::fs::write(dir.join("data.csv"), "a,b").unwrap();

    assert!(orange_aide::data::load_directory(&dir).is_err());

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn load_directory_rejects_path_that_is_not_a_directory() {
    let missing: std::path::PathBuf =
        std::env::temp_dir().join("orange_aide_definitely_missing_dir");

    assert!(orange_aide::data::load_directory(&missing).is_err());
}



fn tokenizer_test_corpus() -> String {
    let words: [&str; 24] = [
        "the", "detective", "examined", "window", "carefully", "because",
        "yesterday", "morning", "station", "platform", "gentleman",
        "revolver", "staircase", "evidence", "conclusion", "mysterious",
        "telegram", "landlady", "coachman", "fortnight", "garden",
        "lantern", "whispered", "silence",
    ];

    let mut state: u64 = 12345;
    let mut text: String = String::new();

    for _ in 0..600 {
        for _ in 0..12 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);

            let index: usize = (state >> 33) as usize % words.len();

            text.push_str(words[index]);
            text.push(' ');
        }

        text.push('\n');
    }

    text
}

fn train_test_tokenizer(name: &str, vocab_size: usize) -> (std::path::PathBuf, usize) {
    let dir = make_temp_dir(name);

    std::fs::write(dir.join("book.txt"), tokenizer_test_corpus()).unwrap();

    let files = orange_aide::data::list_text_files(&dir).unwrap();
    let output = dir.join("tokenizer.json");

    let size: usize =
        orange_aide::data::train_tokenizer_from(&files, &output, vocab_size).unwrap();

    (dir, size)
}

#[test]
fn tokenizer_tokens_do_not_span_word_boundaries() {
    let (dir, _) = train_test_tokenizer("tok_no_span", 400);

    let tokenizer =
        tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();

    let encoding = tokenizer
        .encode("the detective examined the window carefully because the gentleman", false)
        .unwrap();

    for token in encoding.get_tokens() {
        // A token may start with the space marker, but must not contain
        // a second one: that would glue several words together.
        assert!(
            !token.trim_start_matches('\u{120}').contains('\u{120}'),
            "token {token:?} spans a word boundary"
        );
    }

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn tokenizer_round_trips_characters_it_never_saw() {
    let (dir, _) = train_test_tokenizer("tok_unseen", 400);

    let tokenizer =
        tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();

    let text: &str = "the cafe\u{e9} and na\u{ef}ve \u{65e5}\u{672c} detective";

    let encoding = tokenizer.encode(text, false).unwrap();
    let decoded: String = tokenizer.decode(encoding.get_ids(), false).unwrap();

    assert_eq!(decoded, text);

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn train_tokenizer_from_respects_requested_vocab_size() {
    let (dir_small, small) = train_test_tokenizer("tok_small", 300);
    let (dir_big, big) = train_test_tokenizer("tok_big", 600);

    assert!(small <= 300);
    assert!(big <= 600);
    assert!(big > small);

    let loaded =
        tokenizers::Tokenizer::from_file(dir_big.join("tokenizer.json")).unwrap();
    assert_eq!(loaded.get_vocab_size(true), big);

    std::fs::remove_dir_all(&dir_small).unwrap();
    std::fs::remove_dir_all(&dir_big).unwrap();
}

#[test]
fn train_tokenizer_from_rejects_empty_file_list_and_zero_vocab() {
    let dir = make_temp_dir("tok_rejects");
    let output = dir.join("out.json");

    let none: Vec<std::path::PathBuf> = Vec::new();
    assert!(orange_aide::data::train_tokenizer_from(&none, &output, 300).is_err());

    std::fs::write(dir.join("book.txt"), tokenizer_test_corpus()).unwrap();
    let files = orange_aide::data::list_text_files(&dir).unwrap();
    assert!(orange_aide::data::train_tokenizer_from(&files, &output, 0).is_err());

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn interleaved_split_puts_every_nth_chunk_in_validation() {
    let tokens: Vec<u32> = (0..1000).collect();

    let (train, validation) =
        orange_aide::data::split_tokens_interleaved(&tokens, 100, 5).unwrap();

    let expected_validation: Vec<u32> =
        (400..500).chain(900..1000).collect();

    assert_eq!(validation, expected_validation);
    assert_eq!(train.len(), 800);
    assert_eq!(&train[..5], &[0, 1, 2, 3, 4]);
}

#[test]
fn interleaved_split_uses_every_token_exactly_once() {
    let tokens: Vec<u32> = (0..1234).collect();

    let (train, validation) =
        orange_aide::data::split_tokens_interleaved(&tokens, 100, 4).unwrap();

    assert_eq!(train.len() + validation.len(), tokens.len());

    let mut combined: Vec<u32> = train.clone();
    combined.extend(validation.iter().copied());
    combined.sort();

    assert_eq!(combined, tokens);
}

#[test]
fn interleaved_split_keeps_the_partial_last_chunk_in_training() {
    // 1050 tokens: ten full chunks of 100 plus a partial chunk of 50.
    let tokens: Vec<u32> = (0..1050).collect();

    let (train, validation) =
        orange_aide::data::split_tokens_interleaved(&tokens, 100, 5).unwrap();

    assert_eq!(validation.len() % 100, 0);
    assert!(train.contains(&1049));
}

#[test]
fn interleaved_split_rejects_a_split_whose_only_validation_chunk_is_partial() {
    // The only candidate validation chunk (index 10) holds just 50 tokens.
    let tokens: Vec<u32> = (0..1050).collect();

    assert!(orange_aide::data::split_tokens_interleaved(&tokens, 100, 11).is_err());
}

#[test]
fn interleaved_split_spreads_validation_across_every_book() {
    // Ten "books" of 1000 tokens each, labelled by their first digit.
    let tokens: Vec<u32> = (0..10_000).collect();

    let (_train, validation) =
        orange_aide::data::split_tokens_interleaved(&tokens, 100, 10).unwrap();

    for book in 0..10u32 {
        let range = (book * 1000)..((book + 1) * 1000);
        assert!(
            validation.iter().any(|token| range.contains(token)),
            "book {book} has no validation tokens"
        );
    }
}

#[test]
fn interleaved_split_rejects_invalid_settings() {
    let tokens: Vec<u32> = (0..1000).collect();

    assert!(orange_aide::data::split_tokens_interleaved(&tokens, 0, 5).is_err());
    assert!(orange_aide::data::split_tokens_interleaved(&tokens, 100, 1).is_err());
    assert!(orange_aide::data::split_tokens_interleaved(&tokens, 100, 0).is_err());

    // Too few tokens to contain even one validation chunk.
    let few: Vec<u32> = (0..250).collect();
    assert!(orange_aide::data::split_tokens_interleaved(&few, 100, 5).is_err());
}


fn write_books(dir: &std::path::Path, texts: &[&str]) -> Vec<std::path::PathBuf> {
    let mut paths: Vec<std::path::PathBuf> = Vec::new();

    for (index, text) in texts.iter().enumerate() {
        let path = dir.join(format!("book_{index:03}.txt"));
        std::fs::write(&path, text).unwrap();
        paths.push(path);
    }

    paths
}

const BOOK_A: &str = "The old man said that he would go home. It was a dark night.";
const BOOK_B: &str = "She looked at the window and thought of the long road ahead.";
const BOOK_C: &str = "Holmes sat in silence while the detective examined the room.";

#[test]
fn tokenize_files_matches_tokenizing_each_file_separately() {
    let dir = make_temp_dir("tokenize_files_separate");
    let files = write_books(&dir, &[BOOK_A, BOOK_B, BOOK_C]);
    let tokenizer = orange_aide::data::load_tokenizer().unwrap();

    let mut expected: Vec<u32> = Vec::new();
    for text in [BOOK_A, BOOK_B, BOOK_C] {
        expected.extend(orange_aide::data::tokenize_text(&tokenizer, text).unwrap());
    }

    let actual = orange_aide::data::tokenize_files(&tokenizer, &files, 1_000_000).unwrap();

    assert_eq!(actual, expected);

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn tokenize_files_gives_the_same_result_for_any_batch_size() {
    let dir = make_temp_dir("tokenize_files_batches");
    let files = write_books(&dir, &[BOOK_A, BOOK_B, BOOK_C, BOOK_A, BOOK_B]);
    let tokenizer = orange_aide::data::load_tokenizer().unwrap();

    let one_at_a_time = orange_aide::data::tokenize_files(&tokenizer, &files, 1).unwrap();
    let all_at_once = orange_aide::data::tokenize_files(&tokenizer, &files, 10_000_000).unwrap();

    assert_eq!(one_at_a_time, all_at_once);

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn tokenize_files_skips_blank_files() {
    let dir = make_temp_dir("tokenize_files_blank");
    let files = write_books(&dir, &[BOOK_A, "   \n  ", BOOK_B]);
    let tokenizer = orange_aide::data::load_tokenizer().unwrap();

    let with_blank = orange_aide::data::tokenize_files(&tokenizer, &files, 1_000_000).unwrap();
    let without = orange_aide::data::tokenize_files(
        &tokenizer,
        &[files[0].clone(), files[2].clone()],
        1_000_000,
    )
    .unwrap();

    assert_eq!(with_blank, without);

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn tokenize_files_rejects_empty_input_and_a_zero_batch() {
    let dir = make_temp_dir("tokenize_files_rejects");
    let files = write_books(&dir, &[BOOK_A]);
    let tokenizer = orange_aide::data::load_tokenizer().unwrap();

    let none: Vec<std::path::PathBuf> = Vec::new();

    assert!(orange_aide::data::tokenize_files(&tokenizer, &none, 1000).is_err());
    assert!(orange_aide::data::tokenize_files(&tokenizer, &files, 0).is_err());

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn token_cache_round_trips() {
    let dir = make_temp_dir("token_cache_round_trip");
    let path = dir.join("tokens.bin");
    let ids: Vec<u32> = (0..10_000u32).map(|i| i % 1999).collect();

    orange_aide::data::save_token_cache(&path, 42, &ids).unwrap();

    let loaded = orange_aide::data::load_token_cache(&path, 42).unwrap();

    assert_eq!(loaded, Some(ids));

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn token_cache_with_a_different_fingerprint_is_ignored() {
    let dir = make_temp_dir("token_cache_fingerprint");
    let path = dir.join("tokens.bin");

    orange_aide::data::save_token_cache(&path, 42, &[1, 2, 3]).unwrap();

    assert_eq!(orange_aide::data::load_token_cache(&path, 43).unwrap(), None);

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn token_cache_that_is_missing_or_cut_off_is_ignored() {
    let dir = make_temp_dir("token_cache_cut_off");
    let path = dir.join("tokens.bin");

    assert_eq!(orange_aide::data::load_token_cache(&path, 1).unwrap(), None);

    orange_aide::data::save_token_cache(&path, 1, &(0..1000u32).collect::<Vec<u32>>())
        .unwrap();

    let bytes = std::fs::read(&path).unwrap();
    std::fs::write(&path, &bytes[..bytes.len() - 10]).unwrap();

    assert_eq!(orange_aide::data::load_token_cache(&path, 1).unwrap(), None);

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn token_fingerprint_changes_when_a_book_changes() {
    let dir = make_temp_dir("token_fingerprint");
    let files = write_books(&dir, &[BOOK_A, BOOK_B]);
    let tokenizer_path = std::path::Path::new("tokenizer/tokenizer.json");

    let first = orange_aide::data::token_fingerprint(tokenizer_path, &files).unwrap();
    let again = orange_aide::data::token_fingerprint(tokenizer_path, &files).unwrap();
    assert_eq!(first, again);

    std::fs::write(&files[1], format!("{BOOK_B} And one more sentence.")).unwrap();

    let changed = orange_aide::data::token_fingerprint(tokenizer_path, &files).unwrap();
    assert_ne!(first, changed);

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn load_or_tokenize_builds_then_reuses_then_refreshes_the_cache() {
    let dir = make_temp_dir("load_or_tokenize");
    let files = write_books(&dir, &[BOOK_A, BOOK_B]);
    let cache = dir.join("cache").join("tokens.bin");
    let tokenizer = orange_aide::data::load_tokenizer().unwrap();
    let tokenizer_path = std::path::Path::new("tokenizer/tokenizer.json");

    let first = orange_aide::data::load_or_tokenize(
        &tokenizer, tokenizer_path, &files, &cache, 1_000_000,
    )
    .unwrap();

    assert!(cache.is_file());
    assert_eq!(
        first,
        orange_aide::data::tokenize_files(&tokenizer, &files, 1_000_000).unwrap()
    );

    let second = orange_aide::data::load_or_tokenize(
        &tokenizer, tokenizer_path, &files, &cache, 1_000_000,
    )
    .unwrap();
    assert_eq!(first, second);

    // Changing a book must not return the stale cache.
    std::fs::write(&files[0], format!("{BOOK_A} Another sentence appears here.")).unwrap();

    let third = orange_aide::data::load_or_tokenize(
        &tokenizer, tokenizer_path, &files, &cache, 1_000_000,
    )
    .unwrap();
    assert_ne!(first, third);
    assert_eq!(
        third,
        orange_aide::data::tokenize_files(&tokenizer, &files, 1_000_000).unwrap()
    );

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn files_sampled_for_the_tokenizer_respect_the_limit_and_spread_out() {
    let dir = make_temp_dir("sample_files");
    let texts: Vec<String> = (0..100).map(|_| "x".repeat(1000)).collect();
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let files = write_books(&dir, &refs);

    let everything = orange_aide::data::sample_files_up_to_bytes(&files, 1_000_000).unwrap();
    assert_eq!(everything, files);

    let sample = orange_aide::data::sample_files_up_to_bytes(&files, 10_000).unwrap();

    assert!(!sample.is_empty());
    assert!(sample.len() <= 10);
    assert_eq!(sample[0], files[0]);

    let last_index = files.iter().position(|f| f == sample.last().unwrap()).unwrap();
    assert!(last_index >= 80, "sample is bunched at the start: {last_index}");

    let mut sorted = sample.clone();
    sorted.sort();
    assert_eq!(sample, sorted);

    let none: Vec<std::path::PathBuf> = Vec::new();
    assert!(orange_aide::data::sample_files_up_to_bytes(&none, 100).is_err());

    std::fs::remove_dir_all(&dir).unwrap();
}


























