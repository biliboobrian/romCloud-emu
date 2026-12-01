//! sceClib : chaînes, mémoire, textes formatés.
use super::F;
use crate::vita::Vita;

/// Arguments variables (AAPCS) : registres puis pile, ou liste déjà en mémoire.
enum Args {
    Regs(usize),
    List(u32),
}
impl Args {
    fn u32(&mut self, v: &Vita) -> u32 {
        match self {
            Args::Regs(i) => {
                *i += 1;
                v.a(*i - 1)
            }
            Args::List(p) => {
                *p += 4;
                v.mem.r32(*p - 4)
            }
        }
    }
    fn u64(&mut self, v: &Vita) -> u64 {
        // Aligné sur deux mots.
        match self {
            Args::Regs(i) => {
                *i = (*i + 1) & !1;
                *i += 2;
                v.a64(*i - 2)
            }
            Args::List(p) => {
                *p = (*p + 7) & !7;
                *p += 8;
                v.mem.r64(*p - 8)
            }
        }
    }
}

fn float(x: f64, conv: u8, prec: usize, alt: bool) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return "inf".into();
    }
    let x = x.abs();
    let exp = |x: f64, p: usize| {
        let s = format!("{x:.p$e}");
        let (m, e) = s.split_once('e').unwrap();
        let e: i32 = e.parse().unwrap();
        (m.to_string(), e)
    };
    match conv {
        b'f' => format!("{x:.prec$}"),
        b'e' => {
            let (m, e) = exp(x, prec);
            format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
        }
        _ => {
            let p = prec.max(1);
            let (m, e) = exp(x, p - 1);
            let trim = |s: String| if alt || !s.contains('.') { s } else { s.trim_end_matches('0').trim_end_matches('.').to_string() };
            if e < -4 || e >= p as i32 {
                format!("{}e{}{:02}", trim(m), if e < 0 { '-' } else { '+' }, e.abs())
            } else {
                trim(format!("{x:.*}", (p as i32 - 1 - e).max(0) as usize))
            }
        }
    }
}

fn format(v: &Vita, f: &str, args: &mut Args) -> String {
    let b = f.as_bytes();
    let mut out: Vec<u8> = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] != b'%' {
            out.push(b[i]);
            i += 1;
            continue;
        }
        i += 1;
        let (mut left, mut zero, mut plus, mut space, mut alt) = (false, false, false, false, false);
        while i < b.len() {
            match b[i] {
                b'-' => left = true,
                b'0' => zero = true,
                b'+' => plus = true,
                b' ' => space = true,
                b'#' => alt = true,
                _ => break,
            }
            i += 1;
        }
        let mut num = |i: &mut usize, args: &mut Args| -> Option<i32> {
            if b.get(*i) == Some(&b'*') {
                *i += 1;
                return Some(args.u32(v) as i32);
            }
            let s = *i;
            while *i < b.len() && b[*i].is_ascii_digit() {
                *i += 1;
            }
            std::str::from_utf8(&b[s..*i]).ok().and_then(|x| x.parse().ok())
        };
        let mut width = num(&mut i, args).unwrap_or(0);
        if width < 0 {
            left = true;
            width = -width;
        }
        let width = width.min(4096) as usize;
        let mut prec: Option<usize> = None;
        if b.get(i) == Some(&b'.') {
            i += 1;
            prec = Some(num(&mut i, args).unwrap_or(0).clamp(0, 4096) as usize);
        }
        let mut size = 4;
        while i < b.len() {
            match b[i] {
                b'l' if b.get(i + 1) == Some(&b'l') => {
                    size = 8;
                    i += 1;
                }
                b'l' | b'z' | b't' => {}
                b'j' | b'q' | b'L' => size = 8,
                b'h' if b.get(i + 1) == Some(&b'h') => {
                    size = 1;
                    i += 1;
                }
                b'h' => size = 2,
                _ => break,
            }
            i += 1;
        }
        let Some(&c) = b.get(i) else { break };
        i += 1;
        let (sign, body): (&str, Vec<u8>) = match c {
            b'd' | b'i' => {
                let x = match size {
                    8 => args.u64(v) as i64,
                    2 => args.u32(v) as i16 as i64,
                    1 => args.u32(v) as i8 as i64,
                    _ => args.u32(v) as i32 as i64,
                };
                let d = x.unsigned_abs().to_string();
                let d = if d.len() < prec.unwrap_or(0) { format!("{}{d}", "0".repeat(prec.unwrap() - d.len())) } else { d };
                (if x < 0 { "-" } else if plus { "+" } else if space { " " } else { "" }, d.into_bytes())
            }
            b'u' | b'x' | b'X' | b'o' | b'p' => {
                let x = match size {
                    8 => args.u64(v),
                    2 => args.u32(v) as u16 as u64,
                    1 => args.u32(v) as u8 as u64,
                    _ => args.u32(v) as u64,
                };
                let d = match c {
                    b'u' => x.to_string(),
                    b'x' | b'p' => format!("{x:x}"),
                    b'X' => format!("{x:X}"),
                    _ => format!("{x:o}"),
                };
                let d = if d.len() < prec.unwrap_or(0) { format!("{}{d}", "0".repeat(prec.unwrap() - d.len())) } else { d };
                (if (alt && x != 0 && c == b'x') || c == b'p' { "0x" } else if alt && x != 0 && c == b'X' { "0X" } else { "" }, d.into_bytes())
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' => {
                let x = f64::from_bits(args.u64(v));
                let s = float(x, c.to_ascii_lowercase(), prec.unwrap_or(6), alt);
                let s = if c.is_ascii_uppercase() { s.to_uppercase() } else { s };
                (if x.is_sign_negative() && !x.is_nan() { "-" } else if plus { "+" } else if space { " " } else { "" }, s.into_bytes())
            }
            b'c' => ("", vec![args.u32(v) as u8]),
            b's' => {
                let p = args.u32(v);
                let mut s = Vec::new();
                if p == 0 {
                    s.extend_from_slice(b"(null)");
                } else {
                    let max = prec.unwrap_or(65536);
                    while s.len() < max {
                        let c = v.mem.r8(p + s.len() as u32);
                        if c == 0 {
                            break;
                        }
                        s.push(c);
                    }
                }
                ("", s)
            }
            b'%' => ("", vec![b'%']),
            _ => ("", vec![]),
        };
        let n = sign.len() + body.len();
        let pad = width.saturating_sub(n);
        let zero = zero && !left && matches!(c, b'd' | b'i' | b'u' | b'x' | b'X' | b'o' | b'f' | b'F' | b'e' | b'E' | b'g' | b'G') && (prec.is_none() || !matches!(c, b'd' | b'i' | b'u' | b'x' | b'X' | b'o'));
        if !left && !zero {
            out.extend(std::iter::repeat_n(b' ', pad));
        }
        out.extend_from_slice(sign.as_bytes());
        if zero {
            out.extend(std::iter::repeat_n(b'0', pad));
        }
        out.extend_from_slice(&body);
        if left {
            out.extend(std::iter::repeat_n(b' ', pad));
        }
    }
    // Octets quelconques : gardés tels quels.
    unsafe { String::from_utf8_unchecked(out) }
}

fn raw_cstr(v: &Vita, a: u32) -> String {
    let mut b = Vec::new();
    while b.len() < 1 << 20 {
        let c = v.mem.r8(a.wrapping_add(b.len() as u32));
        if c == 0 {
            break;
        }
        b.push(c);
    }
    unsafe { String::from_utf8_unchecked(b) }
}

impl Vita {
    pub fn print(&mut self, s: &[u8]) {
        self.output.extend_from_slice(s);
        if std::env::var("VITA_TTY").is_ok() {
            eprint!("{}", String::from_utf8_lossy(s));
        }
    }
}

fn printf(v: &mut Vita) -> u32 {
    let f = raw_cstr(v, v.a(0));
    let s = format(v, &f, &mut Args::Regs(1));
    v.print(s.as_bytes());
    s.len() as u32
}
fn dprintf(v: &mut Vita) -> u32 {
    let f = raw_cstr(v, v.a(1));
    let s = format(v, &f, &mut Args::Regs(2));
    v.print(s.as_bytes());
    s.len() as u32
}
fn vprintf(v: &mut Vita) -> u32 {
    let f = raw_cstr(v, v.a(0));
    let s = format(v, &f, &mut Args::List(v.a(1)));
    v.print(s.as_bytes());
    s.len() as u32
}
fn put(v: &mut Vita, d: u32, n: u32, s: &str) -> u32 {
    if n > 0 {
        let b = s.as_bytes();
        let k = b.len().min(n as usize - 1);
        v.mem.slice_mut(d, k as u32).copy_from_slice(&b[..k]);
        v.mem.w8(d + k as u32, 0);
    }
    s.len() as u32
}
fn snprintf(v: &mut Vita) -> u32 {
    let (d, n, f) = (v.a(0), v.a(1), raw_cstr(v, v.a(2)));
    let s = format(v, &f, &mut Args::Regs(3));
    put(v, d, n, &s)
}
fn vsnprintf(v: &mut Vita) -> u32 {
    let (d, n, f) = (v.a(0), v.a(1), raw_cstr(v, v.a(2)));
    let s = format(v, &f, &mut Args::List(v.a(3)));
    put(v, d, n, &s)
}
fn memset(v: &mut Vita) -> u32 {
    let (d, c, n) = (v.a(0), v.a(1), v.a(2));
    v.mem.slice_mut(d, n).fill(c as u8);
    d
}
fn memmove(v: &mut Vita) -> u32 {
    let (d, s, n) = (v.a(0), v.a(1), v.a(2));
    if n != 0 && v.mem.ok(d, n) && v.mem.ok(s, n) {
        // SAFETY : plages vérifiées.
        unsafe { std::ptr::copy(v.mem.ptr(s), v.mem.ptr(d), n as usize) }
    }
    d
}
fn memcmp(v: &mut Vita) -> u32 {
    let (a, b, n) = (v.a(0), v.a(1), v.a(2));
    for i in 0..n {
        let (x, y) = (v.mem.r8(a.wrapping_add(i)), v.mem.r8(b.wrapping_add(i)));
        if x != y {
            return (x as i32 - y as i32) as u32;
        }
    }
    0
}
fn memchr(v: &mut Vita) -> u32 {
    let (a, c, n) = (v.a(0), v.a(1) as u8, v.a(2));
    (0..n).find(|&i| v.mem.r8(a + i) == c).map_or(0, |i| a + i)
}
fn cmp(v: &mut Vita, n: u32, fold: bool) -> u32 {
    let (a, b) = (v.a(0), v.a(1));
    for i in 0..n {
        let (mut x, mut y) = (v.mem.r8(a.wrapping_add(i)), v.mem.r8(b.wrapping_add(i)));
        if fold {
            x = x.to_ascii_lowercase();
            y = y.to_ascii_lowercase();
        }
        if x != y {
            return (x as i32 - y as i32) as u32;
        }
        if x == 0 {
            break;
        }
    }
    0
}
fn strcmp(v: &mut Vita) -> u32 {
    cmp(v, u32::MAX, false)
}
fn strncmp(v: &mut Vita) -> u32 {
    let n = v.a(2);
    cmp(v, n, false)
}
fn strncasecmp(v: &mut Vita) -> u32 {
    let n = v.a(2);
    cmp(v, n, true)
}
fn strnlen(v: &mut Vita) -> u32 {
    let (a, n) = (v.a(0), v.a(1));
    (0..n).find(|&i| v.mem.r8(a.wrapping_add(i)) == 0).unwrap_or(n)
}
fn strncpy(v: &mut Vita) -> u32 {
    let (d, s, n) = (v.a(0), v.a(1), v.a(2));
    let mut end = false;
    for i in 0..n {
        let c = if end { 0 } else { v.mem.r8(s + i) };
        end |= c == 0;
        v.mem.w8(d + i, c);
    }
    d
}
fn strncat(v: &mut Vita) -> u32 {
    let (d, s, n) = (v.a(0), v.a(1), v.a(2));
    let l = raw_cstr(v, d).len() as u32;
    for i in 0..n {
        let c = v.mem.r8(s + i);
        v.mem.w8(d + l + i, c);
        if c == 0 {
            return d;
        }
    }
    v.mem.w8(d + l + n, 0);
    d
}
fn strchr(v: &mut Vita) -> u32 {
    let (a, c) = (v.a(0), v.a(1) as u8);
    let s = raw_cstr(v, a);
    let n = s.len() as u32;
    if c == 0 { a + n } else { s.bytes().position(|x| x == c).map_or(0, |i| a + i as u32) }
}
fn strrchr(v: &mut Vita) -> u32 {
    let (a, c) = (v.a(0), v.a(1) as u8);
    let s = raw_cstr(v, a);
    if c == 0 { a + s.len() as u32 } else { s.bytes().rposition(|x| x == c).map_or(0, |i| a + i as u32) }
}
fn strstr(v: &mut Vita) -> u32 {
    let a = v.a(0);
    let (s, t) = (raw_cstr(v, a), raw_cstr(v, v.a(1)));
    let (s, t) = (s.as_bytes(), t.as_bytes());
    if t.is_empty() {
        return a;
    }
    s.windows(t.len()).position(|w| w == t).map_or(0, |i| a + i as u32)
}
fn tolower(v: &mut Vita) -> u32 {
    (v.a(0) as u8).to_ascii_lowercase() as u32
}
fn toupper(v: &mut Vita) -> u32 {
    (v.a(0) as u8).to_ascii_uppercase() as u32
}
fn ctype(v: &mut Vita) -> u32 {
    let c = v.a(0) as u8;
    c.is_ascii_uppercase() as u32 | (c.is_ascii_lowercase() as u32) << 1 | (c.is_ascii_digit() as u32) << 2 | (c.is_ascii_whitespace() as u32) << 3 | (c.is_ascii_punctuation() as u32) << 4 | (c.is_ascii_control() as u32) << 5
}

pub const TABLE: &[(&str, F)] = &[
    ("sceClibPrintf", printf),
    ("sceClibDprintf", dprintf),
    ("sceClibVprintf", vprintf),
    ("sceClibSnprintf", snprintf),
    ("sceClibVsnprintf", vsnprintf),
    ("sceClibMemset", memset),
    ("sceClibMemcpy", memmove),
    ("sceClibMemcpy_safe", memmove),
    ("sceClibMemmove", memmove),
    ("sceClibMemcmp", memcmp),
    ("sceClibMemchr", memchr),
    ("sceClibStrcmp", strcmp),
    ("sceClibStrncmp", strncmp),
    ("sceClibStrncasecmp", strncasecmp),
    ("sceClibStrnlen", strnlen),
    ("sceClibStrncpy", strncpy),
    ("sceClibStrncat", strncat),
    ("sceClibStrchr", strchr),
    ("sceClibStrrchr", strrchr),
    ("sceClibStrstr", strstr),
    ("sceClibTolower", tolower),
    ("sceClibToupper", toupper),
    ("sceClibLookCtypeTable", ctype),
];
