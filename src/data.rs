use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use std::path::{Path, PathBuf};
use tokenizers::AddedToken;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::{BPE, BpeTrainer};
use tokenizers::pre_tokenizers::byte_level::ByteLevel as ByteLevelPreTokenizer;
use tokenizers::tokenizer::{Tokenizer, TokenizerImpl};

/// Number of text pieces the tokenizer learns. To change it: edit this
/// number, run `train-tokenizer`, then train with `--fresh` (a new
/// vocabulary makes old checkpoints unusable).
pub const TOKENIZER_VOCAB_SIZE: usize = 10_000;

/// Trains the tokenizer on every .txt file in `data/` and saves it to
/// `tokenizer/tokenizer.json`.
pub fn train_tokenizer() -> Result<()> {
    let files: Vec<PathBuf> = list_text_files(Path::new("data"))?;

    let files: Vec<PathBuf> = sample_files_up_to_bytes(&files, 1_500_000_000)?; //1.5 gb

    if files.is_empty() {
        anyhow::bail!("No .txt files found in the data directory");
    }

    println!("Training tokenizer on {} file(s):", files.len());
    for file in &files {
        println!("  {}", file.display());
    }

    std::fs::create_dir_all("tokenizer")?;

    let actual: usize = train_tokenizer_from(
        &files,
        Path::new("tokenizer/tokenizer.json"),
        TOKENIZER_VOCAB_SIZE,
    )?;

    println!(
        "Tokenizer trained and saved. Vocabulary size: {actual} (requested {TOKENIZER_VOCAB_SIZE})."
    );

    Ok(())
}

/// Trains a tokenizer on the given files, saves it to `output_path`, and
/// returns the vocabulary size it actually ended up with.
///
/// Words are split first (GPT-2 style), so no token ever glues several
/// words together, and all 256 byte values are in the starting alphabet,
/// so any character can be encoded and decoded.
pub fn train_tokenizer_from(
    files: &[PathBuf],
    output_path: &Path,
    vocab_size: usize,
) -> Result<usize> {
    if files.is_empty() {
        anyhow::bail!("No files to train the tokenizer on");
    }

    if vocab_size == 0 {
        anyhow::bail!("Vocabulary size must be greater than zero");
    }

    let mut tokenizer: TokenizerImpl<
        BPE,
        tokenizers::normalizers::NormalizerWrapper,
        tokenizers::pre_tokenizers::PreTokenizerWrapper,
        tokenizers::processors::PostProcessorWrapper,
        tokenizers::decoders::DecoderWrapper,
    > = TokenizerImpl::new(BPE::default());

    // The last argument turns on word splitting (use_regex).
    tokenizer.with_pre_tokenizer(Some(ByteLevelPreTokenizer::new(false, true, true)));
    tokenizer.with_decoder(Some(ByteLevelDecoder::default()));

    let mut trainer: BpeTrainer = BpeTrainer::builder()
        .vocab_size(vocab_size)
        .min_frequency(2)
        .initial_alphabet(
            ByteLevelPreTokenizer::alphabet()
                .into_iter()
                .collect::<std::collections::HashSet<char>>(),
        )
        .special_tokens(vec![
            AddedToken::from("<PAD>", true),
            AddedToken::from("<UNK>", true),
            AddedToken::from("<BOS>", true),
            AddedToken::from("<EOS>", true),
        ])
        .build();

    let file_names: Vec<String> = files
        .iter()
        .map(|path| path.to_string_lossy().to_string())
        .collect();

    tokenizer
        .train_from_files(&mut trainer, file_names)
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;

    tokenizer
        .save(output_path, false)
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;

    let test_cases: [&str; 3] = ["Once upon a time", "Hello, world!", "The Verdict\nA story."];

    for test_text in test_cases {
        let encoding = tokenizer
            .encode(test_text, false)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;

        let decoded: String = tokenizer
            .decode(encoding.get_ids(), false)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;

        println!("Input:   {test_text:?}");
        println!("Tokens:  {:?}", encoding.get_tokens());
        println!("Decoded: {decoded:?}");

        if decoded == test_text {
            println!("Round-trip test passed.");
        } else {
            println!("Round-trip test FAILED.");
        }

        println!();
    }

    Ok(tokenizer.get_vocab_size(true))
}

pub fn batch_to_tensors(
    inputs: &[Vec<u32>],
    targets: &[Vec<u32>],
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    if inputs.len() != targets.len() {
        anyhow::bail!("Input and target batch sizes do not match");
    }

    if inputs.is_empty() {
        anyhow::bail!("Batch cannot be empty");
    }

    let sequence_length: usize = inputs[0].len();

    if sequence_length == 0 {
        anyhow::bail!("Sequence length cannot be zero");
    }

    for input in inputs {
        if input.len() != sequence_length {
            anyhow::bail!("Input sequences have different lengths");
        }
    }

    for target in targets {
        if target.len() != sequence_length {
            anyhow::bail!("Target sequences have different lengths");
        }
    }

    let batch_size: usize = inputs.len();

    let input_values: Vec<u32> = inputs.iter().flatten().copied().collect();
    let target_values: Vec<u32> = targets.iter().flatten().copied().collect();

    let input_tensor: Tensor =
        Tensor::new(input_values.as_slice(), device)?.reshape((batch_size, sequence_length))?;

    let target_tensor: Tensor =
        Tensor::new(target_values.as_slice(), device)?.reshape((batch_size, sequence_length))?;

    Ok((input_tensor, target_tensor))
}

pub fn create_batch(
    token_ids: &[u32],
    sequence_length: usize,
    batch_size: usize,
    start_index: usize,
) -> Option<(Vec<Vec<u32>>, Vec<Vec<u32>>)> {
    if sequence_length == 0 || batch_size == 0 {
        return None;
    }

    let required_tokens: usize = batch_size.checked_add(sequence_length)?;

    if start_index.checked_add(required_tokens)? > token_ids.len() {
        return None;
    }

    let mut inputs: Vec<Vec<u32>> = Vec::with_capacity(batch_size);
    let mut targets: Vec<Vec<u32>> = Vec::with_capacity(batch_size);

    for batch_index in 0..batch_size {
        let start: usize = start_index + batch_index;

        let input: Vec<u32> = token_ids[start..start + sequence_length].to_vec();

        let target: Vec<u32> = token_ids[start + 1..start + sequence_length + 1].to_vec();

        inputs.push(input);
        targets.push(target);
    }

    Some((inputs, targets))
}

pub fn load_tokenizer() -> Result<Tokenizer> {
    let tokenizer: Tokenizer = Tokenizer::from_file("tokenizer/tokenizer.json")
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;

    Ok(tokenizer)
}

pub fn tokenize_text(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    let encoding = tokenizer
        .encode(text, true)
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;

    Ok(encoding.get_ids().to_vec())
}

pub fn load_file(path: &Path) -> Result<String> {
    if !path.is_file() {
        anyhow::bail!("Path is not a file: {}", path.display());
    }

    let extension: String = path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or("")
        .to_lowercase();

    if extension != "txt" {
        anyhow::bail!(
            "Unsupported file type: {}. Only .txt files are supported.",
            path.display()
        );
    }

    let text: String = std::fs::read_to_string(path)?;

    if text.trim().is_empty() {
        anyhow::bail!("Text file is empty: {}", path.display());
    }

    Ok(text)
}

/// All `.txt` files directly inside `dir`, sorted by path so the
/// result is the same on every run.
pub fn list_text_files(dir: &Path) -> Result<Vec<PathBuf>> {
    if !dir.is_dir() {
        anyhow::bail!("Path is not a directory: {}", dir.display());
    }

    let mut files: Vec<PathBuf> = Vec::new();

    for entry in std::fs::read_dir(dir)? {
        let path: PathBuf = entry?.path();

        let is_text_file: bool = path.is_file()
            && path
                .extension()
                .and_then(|ext| ext.to_str())
                .map(|ext| ext.eq_ignore_ascii_case("txt"))
                .unwrap_or(false);

        if is_text_file {
            files.push(path);
        }
    }

    files.sort();

    Ok(files)
}

/// Loads every `.txt` file in `dir` (sorted by path) and joins them
/// with a blank line between files. Empty files are skipped.
pub fn load_directory(dir: &Path) -> Result<String> {
    let mut parts: Vec<String> = Vec::new();

    for path in list_text_files(dir)? {
        let text: String = std::fs::read_to_string(&path)
            .with_context(|| format!("Could not read {}", path.display()))?;

        if !text.trim().is_empty() {
            parts.push(text);
        }
    }

    if parts.is_empty() {
        anyhow::bail!("No non-empty .txt files found in {}", dir.display());
    }

    Ok(parts.join("\n\n"))
}

pub fn create_input_target_sequences(
    token_ids: &[u32],
    sequence_length: usize,
) -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let mut inputs: Vec<Vec<u32>> = Vec::new();
    let mut targets: Vec<Vec<u32>> = Vec::new();

    if sequence_length == 0 || token_ids.len() <= sequence_length {
        return (inputs, targets);
    }

    let number_of_sequences: usize = token_ids.len() - sequence_length;

    for i in 0..number_of_sequences {
        let input: Vec<u32> = token_ids[i..i + sequence_length].to_vec();

        let target: Vec<u32> = token_ids[i + 1..i + sequence_length + 1].to_vec();

        inputs.push(input);
        targets.push(target);
    }

    (inputs, targets)
}

/// Splits a token stream into training and validation parts by dealing out
/// whole chunks: every `validation_every`-th chunk of `chunk_size` tokens
/// goes to validation, the rest to training.
///
/// Unlike `split_tokens` (which cuts off the last part of the stream, i.e.
/// the last few books), this spreads the validation data evenly across
/// every book, so validation loss measures the same kind of text the model
/// trains on. Validation is roughly `1 / validation_every` of the tokens.
/// A partial final chunk always stays in training.
pub fn split_tokens_interleaved(
    token_ids: &[u32],
    chunk_size: usize,
    validation_every: usize,
) -> Result<(Vec<u32>, Vec<u32>)> {
    if chunk_size == 0 {
        anyhow::bail!("Chunk size cannot be zero");
    }

    if validation_every < 2 {
        anyhow::bail!("validation_every must be at least 2");
    }

    let mut training: Vec<u32> = Vec::new();
    let mut validation: Vec<u32> = Vec::new();

    for (index, chunk) in token_ids.chunks(chunk_size).enumerate() {
        let is_validation: bool =
            index % validation_every == validation_every - 1 && chunk.len() == chunk_size;

        if is_validation {
            validation.extend_from_slice(chunk);
        } else {
            training.extend_from_slice(chunk);
        }
    }

    if validation.is_empty() {
        anyhow::bail!(
            "Not enough tokens to form a validation chunk; use more data or a smaller chunk size"
        );
    }

    if training.is_empty() {
        anyhow::bail!("Training data cannot be empty");
    }

    Ok((training, validation))
}

pub fn split_tokens(token_ids: &[u32], validation_fraction: f64) -> Result<(Vec<u32>, Vec<u32>)> {
    if !validation_fraction.is_finite() || validation_fraction <= 0.0 || validation_fraction >= 1.0
    {
        anyhow::bail!("Validation fraction must be greater than 0 and less than 1");
    }

    if token_ids.len() < 2 {
        anyhow::bail!("At least two tokens are required to split the data");
    }

    let validation_size: usize =
        ((token_ids.len() as f64 * validation_fraction).ceil() as usize).max(1);

    let training_size: usize = token_ids.len() - validation_size;

    if training_size == 0 {
        anyhow::bail!("Training data cannot be empty");
    }

    let training_tokens: Vec<u32> = token_ids[..training_size].to_vec();

    let validation_tokens: Vec<u32> = token_ids[training_size..].to_vec();

    Ok((training_tokens, validation_tokens))
}

const TOKEN_CACHE_MAGIC: &[u8; 8] = b"OAIDTOK1";

fn encode_batch_into(
    tokenizer: &Tokenizer,
    texts: &mut Vec<String>,
    ids: &mut Vec<u32>,
) -> Result<()> {
    if texts.is_empty() {
        return Ok(());
    }

    let batch: Vec<String> = std::mem::take(texts);

    let encodings = tokenizer
        .encode_batch(batch, true)
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;

    for encoding in &encodings {
        ids.extend_from_slice(encoding.get_ids());
    }

    Ok(())
}

/// Tokenizes many books without ever holding all of their text in memory.
///
/// Books are read and encoded in batches of roughly `batch_bytes` bytes
/// (encoded in parallel within a batch); only the resulting token numbers
/// are kept. Blank files are skipped. The result is the same for any
/// batch size.
pub fn tokenize_files(
    tokenizer: &Tokenizer,
    files: &[PathBuf],
    batch_bytes: u64,
) -> Result<Vec<u32>> {
    if files.is_empty() {
        anyhow::bail!("No files to tokenize");
    }

    if batch_bytes == 0 {
        anyhow::bail!("Batch size in bytes cannot be zero");
    }

    let mut ids: Vec<u32> = Vec::new();
    let mut texts: Vec<String> = Vec::new();
    let mut batch_size: u64 = 0;

    for path in files {
        let text: String = std::fs::read_to_string(path)
            .with_context(|| format!("Could not read {}", path.display()))?;

        if text.trim().is_empty() {
            continue;
        }

        batch_size += text.len() as u64;
        texts.push(text);

        if batch_size >= batch_bytes {
            encode_batch_into(tokenizer, &mut texts, &mut ids)?;
            batch_size = 0;
        }
    }

    encode_batch_into(tokenizer, &mut texts, &mut ids)?;

    if ids.is_empty() {
        anyhow::bail!("The files contained no text");
    }

    Ok(ids)
}

/// A number that changes whenever the tokenizer file or any book (its name,
/// size, or modification time) changes. Used to know when cached tokens
/// are out of date.
pub fn token_fingerprint(tokenizer_path: &Path, files: &[PathBuf]) -> Result<u64> {
    use std::hash::{Hash, Hasher};

    let mut hasher = std::collections::hash_map::DefaultHasher::new();

    std::fs::read(tokenizer_path)
        .with_context(|| format!("Could not read {}", tokenizer_path.display()))?
        .hash(&mut hasher);

    for path in files {
        let metadata = std::fs::metadata(path)
            .with_context(|| format!("Could not read {}", path.display()))?;

        path.file_name().hash(&mut hasher);
        metadata.len().hash(&mut hasher);

        let modified: u64 = metadata
            .modified()
            .ok()
            .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|duration| duration.as_secs())
            .unwrap_or(0);

        modified.hash(&mut hasher);
    }

    Ok(hasher.finish())
}

/// Saves token numbers to a binary file (4 bytes per token) so they do not
/// have to be recomputed on every run.
pub fn save_token_cache(path: &Path, fingerprint: u64, ids: &[u32]) -> Result<()> {
    use std::io::Write;

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let temporary: PathBuf = path.with_extension("tmp");

    {
        let mut writer = std::io::BufWriter::new(std::fs::File::create(&temporary)?);

        writer.write_all(TOKEN_CACHE_MAGIC)?;
        writer.write_all(&fingerprint.to_le_bytes())?;
        writer.write_all(&(ids.len() as u64).to_le_bytes())?;

        let mut buffer: Vec<u8> = Vec::with_capacity(1 << 20);

        for chunk in ids.chunks(262_144) {
            buffer.clear();

            for id in chunk {
                buffer.extend_from_slice(&id.to_le_bytes());
            }

            writer.write_all(&buffer)?;
        }

        writer.flush()?;
    }

    std::fs::rename(&temporary, path)?;

    Ok(())
}

/// Loads cached token numbers. Returns `None` (not an error) when the file
/// is missing, damaged, cut off, or was made for different books or a
/// different tokenizer.
pub fn load_token_cache(path: &Path, fingerprint: u64) -> Result<Option<Vec<u32>>> {
    use std::io::Read;

    if !path.is_file() {
        return Ok(None);
    }

    let mut reader = std::io::BufReader::new(std::fs::File::open(path)?);

    let mut header = [0u8; 24];

    if reader.read_exact(&mut header).is_err() {
        return Ok(None);
    }

    if &header[..8] != TOKEN_CACHE_MAGIC {
        return Ok(None);
    }

    let stored: u64 = u64::from_le_bytes(header[8..16].try_into().unwrap());

    if stored != fingerprint {
        return Ok(None);
    }

    let count: usize = u64::from_le_bytes(header[16..24].try_into().unwrap()) as usize;

    let expected_length: u64 = 24 + 4 * count as u64;

    if std::fs::metadata(path)?.len() != expected_length {
        return Ok(None);
    }

    let mut ids: Vec<u32> = Vec::with_capacity(count);
    let mut buffer: Vec<u8> = vec![0u8; 1 << 20];
    let mut remaining: usize = count * 4;

    while remaining > 0 {
        let take: usize = remaining.min(buffer.len());

        if reader.read_exact(&mut buffer[..take]).is_err() {
            return Ok(None);
        }

        for bytes in buffer[..take].chunks_exact(4) {
            ids.push(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
        }

        remaining -= take;
    }

    Ok(Some(ids))
}

/// Tokenizes the books, or loads the result from `cache_path` if the books
/// and the tokenizer have not changed since it was written.
pub fn load_or_tokenize(
    tokenizer: &Tokenizer,
    tokenizer_path: &Path,
    files: &[PathBuf],
    cache_path: &Path,
    batch_bytes: u64,
) -> Result<Vec<u32>> {
    let fingerprint: u64 = token_fingerprint(tokenizer_path, files)?;

    if let Some(ids) = load_token_cache(cache_path, fingerprint)? {
        println!(
            "Loaded {} cached tokens from {}",
            ids.len(),
            cache_path.display()
        );
        return Ok(ids);
    }

    println!(
        "Tokenizing {} book(s); the result is cached for next time...",
        files.len()
    );

    let ids: Vec<u32> = tokenize_files(tokenizer, files, batch_bytes)?;

    save_token_cache(cache_path, fingerprint, &ids)?;

    Ok(ids)
}

/// Picks files spread evenly across `files`, never exceeding
/// `max_total_bytes` in total. Use it to train the tokenizer on a
/// representative sample instead of thousands of books.
pub fn sample_files_up_to_bytes(files: &[PathBuf], max_total_bytes: u64) -> Result<Vec<PathBuf>> {
    if files.is_empty() {
        anyhow::bail!("No files to sample from");
    }

    let mut sizes: Vec<u64> = Vec::with_capacity(files.len());

    for path in files {
        sizes.push(std::fs::metadata(path)?.len());
    }

    let total: u64 = sizes.iter().sum();

    if total <= max_total_bytes {
        return Ok(files.to_vec());
    }

    let fraction: f64 = max_total_bytes as f64 / total as f64;
    let target: usize = ((files.len() as f64 * fraction).floor() as usize).max(1);
    let step: f64 = files.len() as f64 / target as f64;

    let mut picked: Vec<usize> = Vec::new();
    let mut used: u64 = 0;

    for k in 0..target {
        let index: usize = ((k as f64 * step) as usize).min(files.len() - 1);

        if used + sizes[index] <= max_total_bytes && !picked.contains(&index) {
            picked.push(index);
            used += sizes[index];
        }
    }

    if picked.is_empty() {
        anyhow::bail!("No file fits within {max_total_bytes} bytes");
    }

    picked.sort();

    Ok(picked
        .into_iter()
        .map(|index| files[index].clone())
        .collect())
}
