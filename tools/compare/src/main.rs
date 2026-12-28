#[cfg(not(target_arch = "aarch64"))]
use rustfft::FftPlannerAvx as SimdPlanner;
#[cfg(target_arch = "aarch64")]
use rustfft::FftPlannerNeon as SimdPlanner;
use rustfft::{num_complex::Complex, Fft, FftDirection, FftNum, FftPlannerScalar};
use std::{
    hint::black_box,
    io::{self, BufRead, Write},
    sync::Arc,
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const LARGE: [usize; 9] = [256, 480, 1023, 1024, 1025, 1200, 1201, 4096, 65536];
const HOLDOUTS: [usize; 11] = [
    512, 2048, 16384, 960, 1440, 992, 1054, 984, 1066, 1153, 1297,
];
const REPS: usize = 101;
const WARMUP: usize = 10;

trait Sample: FftNum + Into<f64> + Default {
    const NAME: &'static str;
    const LIMITS: (f64, f64, f64);
    fn decode(s: &str) -> Result<Self>;
    fn bits(self) -> u64;
}

impl Sample for f32 {
    const NAME: &'static str = "f32";
    const LIMITS: (f64, f64, f64) = (2e-5, 3e-4, 5e-5);
    fn decode(s: &str) -> Result<Self> {
        Ok(Self::from_bits(s.parse()?))
    }
    fn bits(self) -> u64 {
        self.to_bits() as u64
    }
}

impl Sample for f64 {
    const NAME: &'static str = "f64";
    const LIMITS: (f64, f64, f64) = (2e-12, 3e-11, 5e-12);
    fn decode(s: &str) -> Result<Self> {
        Ok(Self::from_bits(s.parse()?))
    }
    fn bits(self) -> u64 {
        self.to_bits()
    }
}

// The odd low bits exercise precision that would be lost in an f32 round trip.
fn input<T: Sample>(n: usize, i: usize) -> Complex<T> {
    let (n, i) = (n as i64, i as i64);
    let r = (i * 73 + i * i * 19 + n * 11 + 17) % 509 - 254;
    let j = (i * 151 + i * i * 7 + n * 23 + 29) % 503 - 251;
    Complex::new(
        T::from_f64((r * 4294967296 + 2 * i + 1) as f64 / 1099511627776.0).unwrap(),
        T::from_f64((j * 4294967296 - 4 * i - 3) as f64 / 2199023255552.0).unwrap(),
    )
}

fn plan<T: Sample>(n: usize, dir: FftDirection, backend: &str) -> Arc<dyn Fft<T>> {
    match backend {
        "scalar" => FftPlannerScalar::new().plan_fft(n, dir),
        "simd" => SimdPlanner::new()
            .expect("RustFFT SIMD unavailable; refusing scalar fallback")
            .plan_fft(n, dir),
        _ => unreachable!(),
    }
}

fn line(reader: &mut impl BufRead) -> Result<String> {
    let mut s = String::new();
    if reader.read_line(&mut s)? == 0 {
        return Err("unexpected EOF".into());
    }
    Ok(s)
}

fn end(reader: &mut impl BufRead) -> Result<()> {
    if !reader.fill_buf()?.is_empty() {
        return Err("unexpected trailing records".into());
    }
    Ok(())
}

#[derive(Debug, Default)]
struct Stats {
    max_abs: f64,
    rms: f64,
    relative_l2: f64,
    max_scaled: f64,
    worst_bin: usize,
}

fn compare<T: Sample>(actual: &[Complex<T>], expected: &[Complex<T>]) -> Result<Stats> {
    if actual.len() != expected.len() || actual.is_empty() {
        return Err("bad bin count".into());
    }
    let n = actual.len() as f64;
    let (floor, rtol, l2_limit) = T::LIMITS;
    let atol = floor * n.sqrt();
    let mut stats = Stats::default();
    let mut energy = 0.0;
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        let err = (a.re.into() - b.re.into()).hypot(a.im.into() - b.im.into());
        let mag = b.re.into().hypot(b.im.into());
        if !err.is_finite() || !mag.is_finite() {
            return Err(format!("non-finite bin {i}").into());
        }
        let scaled = err / (atol + rtol * mag);
        stats.max_abs = stats.max_abs.max(err);
        if scaled > stats.max_scaled {
            stats.max_scaled = scaled;
            stats.worst_bin = i;
        }
        stats.rms += err * err;
        energy += mag * mag;
    }
    stats.relative_l2 = (stats.rms / energy.max(f64::MIN_POSITIVE)).sqrt();
    stats.rms = (stats.rms / n).sqrt();
    if stats.max_scaled > 1.0 || !stats.relative_l2.is_finite() || stats.relative_l2 > l2_limit {
        let i = stats.worst_bin;
        return Err(format!("tolerance exceeded: {stats:?}; Blood={:?} RustFFT={:?}; atol={atol:e} rtol={rtol:e} relative-L2 limit={l2_limit:e}",actual[i],expected[i]).into());
    }
    Ok(stats)
}

fn case<T: Sample>(
    reader: &mut impl BufRead,
    report: &mut impl Write,
    n: usize,
    dir: FftDirection,
) -> Result<bool> {
    let direction = if dir == FftDirection::Forward {
        "forward"
    } else {
        "inverse"
    };
    let header = format!("CASE {} {n} {direction}", T::NAME);
    let record = line(reader)?;
    let both = match record.trim_end().strip_prefix(&header) {
        Some(" both") => true,
        Some(" scalar") if !LARGE.contains(&n) && !HOLDOUTS.contains(&n) => false,
        _ => return Err(format!("expected {header} with matching backend coverage").into()),
    };
    let mut data = Vec::with_capacity(2 * n);
    let mut actual = Vec::with_capacity(2 * n);
    for i in 0..2 * n {
        let row = line(reader)?;
        let mut fields = row.split_whitespace();
        let mut next = || fields.next().ok_or("missing field");
        if next()?.parse::<usize>()? != i {
            return Err(format!("{header}: expected index {i}").into());
        }
        let z = Complex::new(T::decode(next()?)?, T::decode(next()?)?);
        let expected = input::<T>(n, i);
        if z.re.bits() != expected.re.bits() || z.im.bits() != expected.im.bits() {
            return Err(
                format!("{header}: input bits differ at {i}: {z:?} vs {expected:?}").into(),
            );
        }
        data.push(z);
        actual.push(Complex::new(T::decode(next()?)?, T::decode(next()?)?));
        if fields.next().is_some() {
            return Err("extra field".into());
        }
    }
    for backend in ["scalar", "simd"] {
        if backend == "simd" && !both {
            continue;
        }
        let fft = plan(n, dir, backend);
        let mut expected = data.clone();
        let mut scratch = vec![Complex::default(); fft.get_inplace_scratch_len()];
        fft.process_with_scratch(&mut expected, &mut scratch);
        for (block, (a, b)) in actual
            .chunks_exact(n)
            .zip(expected.chunks_exact(n))
            .enumerate()
        {
            let label = format!("{header} {backend} block={block}");
            let stats = compare(a, b).map_err(|e| format!("{label}: {e}"))?;
            writeln!(report,"{label}: inputs=bit-identical bins={n} max_abs={:.8e} rms={:.8e} relative_l2={:.8e} max_scaled={:.6} worst_bin={}",stats.max_abs,stats.rms,stats.relative_l2,stats.max_scaled,stats.worst_bin)?;
        }
    }
    Ok(both)
}

fn check(reader: &mut impl BufRead, report: &mut impl Write) -> Result<()> {
    let mut cases = 0;
    let mut simd = 0;
    for n in (1..=1000).chain(LARGE.into_iter().chain(HOLDOUTS).filter(|&n| n > 1000)) {
        for dir in [FftDirection::Forward, FftDirection::Inverse] {
            simd += usize::from(case::<f32>(reader, report, n, dir)?);
            simd += usize::from(case::<f64>(reader, report, n, dir)?);
            cases += 2;
        }
    }
    end(reader)?;
    writeln!(report,"PASS: {cases} scalar cases, {simd} SIMD cases, two blocks, every complex input/output bin checked")?;
    Ok(())
}

fn median(samples: &mut [u128]) -> u128 {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn benchmark<T: Sample>(n: usize, zero: bool, backend: &str, dir: FftDirection) -> u128 {
    let fft = plan::<T>(n, dir, backend);
    let source: Vec<_> = (0..n)
        .map(|i| {
            if zero {
                Complex::default()
            } else {
                input(n, i)
            }
        })
        .collect();
    let mut data = source.clone();
    let mut scratch = vec![Complex::default(); fft.get_inplace_scratch_len()];
    let mut samples = Vec::with_capacity(REPS);
    for i in 0..REPS + WARMUP {
        data.copy_from_slice(&source);
        let data_view = black_box(data.as_mut_slice());
        let scratch_view = black_box(scratch.as_mut_slice());
        let start = Instant::now();
        fft.process_with_scratch(data_view, scratch_view);
        let ns = start.elapsed().as_nanos();
        black_box(&data);
        if i >= WARMUP {
            samples.push(ns);
        }
    }
    median(&mut samples)
}

fn bench(report: &mut impl Write, mode: &str, options: &[String]) -> Result<()> {
    let dir = if mode == "bench" {
        FftDirection::Forward
    } else {
        FftDirection::Inverse
    };
    let holdouts = options.first().is_some_and(|s| s == "holdouts");
    let mut sizes = LARGE.to_vec();
    if holdouts {
        sizes.extend(HOLDOUTS);
    }
    let mut cases = Vec::new();
    for n in sizes {
        for precision in ["f32", "f64"] {
            for backend in ["scalar", "simd"] {
                for signal in ["zero", "nonzero"] {
                    let run = if precision == "f32" {
                        benchmark::<f32>
                    } else {
                        benchmark::<f64>
                    };
                    let rust = run(n, signal == "zero", backend, dir);
                    cases.push((backend, precision, n, signal, rust));
                }
            }
        }
    }
    // With a client path, start Blood only after all Rust measurements finish.
    // Otherwise the caller has already measured Blood and saved its stream.
    let mut reader: Box<dyn BufRead> = match &options[usize::from(holdouts)..] {
        [] => Box::new(io::stdin().lock()),
        [client] => {
            let mut cmd = std::process::Command::new(client);
            cmd.arg(mode);
            if holdouts {
                cmd.arg("holdouts");
            }
            let output = cmd.stderr(std::process::Stdio::inherit()).output()?;
            if !output.status.success() {
                return Err("Blood benchmark failed".into());
            }
            Box::new(io::Cursor::new(output.stdout))
        }
        _ => return Err("expected [holdouts] [client]".into()),
    };
    writeln!(
        report,
        "backend,precision,n,signal,layout,blood_median_ns,rust_median_ns,blood_over_rust"
    )?;
    for (backend, precision, n, signal, rust) in cases {
        let mut split = Vec::new();
        let mut interleaved = Vec::new();
        for rep in 0..REPS {
            let s = line(&mut reader)?;
            let prefix = format!("TIME {backend} {precision} {n} {signal} {rep} ");
            let mut times = s
                .strip_prefix(&prefix)
                .ok_or_else(|| format!("expected {prefix}, got {s:?}"))?
                .split_whitespace();
            for samples in [&mut split, &mut interleaved] {
                let ns = times.next().ok_or("missing time")?.parse::<u128>()?;
                if ns == 0 {
                    return Err("zero duration; clock resolution is insufficient".into());
                }
                samples.push(ns);
            }
            if times.next().is_some() {
                return Err("extra timing".into());
            }
        }
        for (layout, blood) in [
            ("split", median(&mut split)),
            ("interleaved", median(&mut interleaved)),
        ] {
            writeln!(
                report,
                "{backend},{precision},{n},{signal},{layout},{blood},{rust},{:.6}",
                blood as f64 / rust as f64
            )?;
        }
    }
    end(&mut reader)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut report = io::stdout().lock();
    match args.as_slice() {
        [mode] if mode == "check" => check(&mut io::stdin().lock(), &mut report),
        [mode, options @ ..] if mode == "bench" || mode == "inverse" => {
            bench(&mut report, mode, options)
        }
        _ => Err("usage: bloodfft-compare check < BLOOD_BINS | bench|inverse < BLOOD_TIMES".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_precisions_and_directions_check_each_block() {
        fn exercise<T: Sample>(dir: FftDirection, name: &str) {
            let mut stream = format!("CASE {} 7 {name} scalar\n", T::NAME);
            let data: Vec<_> = (0..14).map(|i| input::<T>(7, i)).collect();
            let mut out = data.clone();
            plan(7, dir, "scalar").process(&mut out);
            for (i, (a, b)) in data.iter().zip(out).enumerate() {
                stream.push_str(&format!(
                    "{i} {} {} {} {}\n",
                    a.re.bits(),
                    a.im.bits(),
                    b.re.bits(),
                    b.im.bits()
                ));
            }
            let mut report = Vec::new();
            case::<T>(&mut stream.as_bytes(), &mut report, 7, dir).unwrap();
            assert_eq!(String::from_utf8(report).unwrap().lines().count(), 2);
        }
        for (dir, name) in [
            (FftDirection::Forward, "forward"),
            (FftDirection::Inverse, "inverse"),
        ] {
            exercise::<f32>(dir, name);
            exercise::<f64>(dir, name);
        }
    }

    #[test]
    fn reject_corrupted_second_block_and_incomplete_streams() {
        let a = input::<f64>(1, 0);
        let b = input::<f64>(1, 1);
        assert_ne!(b.re, b.re as f32 as f64);
        let prefix = format!(
            "CASE f64 1 forward scalar\n0 {0} {1} {0} {1}\n",
            a.re.bits(),
            a.im.bits()
        );
        let failure = |input: u64, output: f64| {
            let data = format!(
                "{prefix}1 {input} {0} {1} {0}\n",
                b.im.bits(),
                output.bits()
            );
            case::<f64>(
                &mut data.as_bytes(),
                &mut io::sink(),
                1,
                FftDirection::Forward,
            )
            .unwrap_err()
            .to_string()
        };
        assert!(failure(b.re.bits() ^ 1, b.re).contains("input bits differ"));
        assert!(failure(b.re.bits(), b.re as f32 as f64).contains("tolerance exceeded"));
        for x in [f64::NAN, f64::INFINITY] {
            assert!(failure(b.re.bits(), x).contains("non-finite"));
        }
        assert!(case::<f64>(
            &mut prefix.as_bytes(),
            &mut io::sink(),
            1,
            FftDirection::Forward
        )
        .unwrap_err()
        .to_string()
        .contains("EOF"));
        assert!(end(&mut "extra".as_bytes()).is_err());
    }

    #[test]
    fn l2_can_fail_even_when_each_bin_passes() {
        let expected = [Complex::new(1f32, 0.0)];
        let actual = [Complex::new(1.0001f32, 0.0)];
        assert!(compare(&actual, &expected).is_err());
    }
}
