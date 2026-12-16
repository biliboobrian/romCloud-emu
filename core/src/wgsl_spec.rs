//! Programmes WGSL réduits à des réglages donnés, avant de les confier au pilote : réglages (`override`)
//! remplacés par leur valeur, branches qui en dépendent tranchées, fonctions recopiées pour leurs arguments
//! constants, le reste retiré. Le pilote (Turnip) passait les deux tiers de la préparation d'un programme à
//! retirer lui-même ce code : 0,6 s par programme, le jeu arrêté pendant ce temps.
//!
//! Sous-ensemble de WGSL : celui de nos programmes. Seuls les entiers `u32` et les booléens sont calculés ;
//! tout le reste est recopié tel quel.

use std::collections::HashMap;
use std::fmt::Write;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Val {
    U(u32),
    B(bool),
}

#[derive(Clone, Debug)]
enum Ex {
    /// Nombre recopié (les `u32` sont des `Val`).
    Num(String),
    Val(Val),
    Id(String),
    /// Nom (avec son type entre chevrons) et arguments.
    Call(String, Vec<Ex>),
    Index(Box<Ex>, Box<Ex>),
    Member(Box<Ex>, String),
    Un(&'static str, Box<Ex>),
    Bin(&'static str, Box<Ex>, Box<Ex>),
}

type Case = (Vec<Ex>, bool, Vec<St>);

#[derive(Clone, Debug)]
enum St {
    /// `let`, `var` ou `const` : mot, nom, type, valeur.
    Decl(String, String, String, Option<Ex>),
    /// Affectation (`=`, `+=`…, `++`).
    Set(Ex, &'static str, Option<Ex>),
    Call(Ex),
    If(Ex, Vec<St>, Option<Vec<St>>),
    Switch(Ex, Vec<Case>),
    For(Option<Box<St>>, Option<Ex>, Option<Box<St>>, Vec<St>),
    Return(Option<Ex>),
    /// `break`, `continue`, `discard`.
    Word(String),
    Block(Vec<St>),
}

#[derive(Clone, Debug)]
struct Func {
    attrs: String,
    /// Paramètres : attributs, nom, type.
    params: Vec<(String, String, String)>,
    ret: String,
    body: Vec<St>,
}

/// Programme lu une fois, réduit autant de fois qu'il faut.
pub struct Source {
    /// Déclarations recopiées telles quelles (structures, variables globales), une par ligne.
    raw: String,
    /// Constantes globales, dans l'ordre : nom, type, valeur.
    consts: Vec<(String, String, Ex)>,
    overrides: Vec<(String, Ex)>,
    funcs: HashMap<String, Func>,
}

type R<T> = Result<T, String>;

// --- Lecture ---

const OPS: [&str; 38] = [
    "<<=", ">>=", "->", "++", "--", "&&", "||", "==", "!=", "<=", ">=", "<<", ">>", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "+", "-", "*", "/", "%", "&", "|", "^", "!", "~", "<", ">", "=", ".", ",", ";", ":",
];

fn lex(s: &str) -> R<Vec<String>> {
    let b = s.as_bytes();
    let word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let mut v = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let (c, a) = (b[i], i);
        if c.is_ascii_whitespace() {
            i += 1;
        } else if b[i..].starts_with(b"//") {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if c.is_ascii_digit() {
            let hex = b[i..].starts_with(b"0x");
            while i < b.len() && (word(b[i]) || b[i] == b'.' || (!hex && (b[i] == b'-' || b[i] == b'+') && b[i - 1] == b'e')) {
                i += 1;
            }
            v.push(s[a..i].to_string());
        } else if word(c) {
            while i < b.len() && word(b[i]) {
                i += 1;
            }
            v.push(s[a..i].to_string());
        } else if b"(){}[]@".contains(&c) {
            v.push((c as char).to_string());
            i += 1;
        } else {
            let o = OPS.iter().find(|o| b[i..].starts_with(o.as_bytes())).ok_or_else(|| format!("caractère inattendu : {c:#x}"))?;
            v.push(o.to_string());
            i += o.len();
        }
    }
    Ok(v)
}

/// Types suivis de chevrons (ailleurs, « < » est une comparaison).
const TEMPLATED: [&str; 6] = ["vec2", "vec3", "vec4", "array", "bitcast", "ptr"];

fn prec(op: &str) -> u8 {
    match op {
        "||" => 1,
        "&&" => 2,
        "|" => 3,
        "^" => 4,
        "&" => 5,
        "==" | "!=" | "<" | ">" | "<=" | ">=" => 6,
        "<<" | ">>" => 7,
        "+" | "-" => 8,
        "*" | "/" | "%" => 9,
        _ => 0,
    }
}

fn op(s: &str) -> &'static str {
    OPS.iter().find(|o| **o == s).copied().unwrap_or("?")
}

struct Parser {
    t: Vec<String>,
    i: usize,
}

impl Parser {
    fn pk(&self) -> &str {
        self.t.get(self.i).map_or("", |s| s)
    }
    fn next(&mut self) -> String {
        self.i += 1;
        self.t.get(self.i - 1).cloned().unwrap_or_default()
    }
    fn eat(&mut self, s: &str) -> bool {
        let y = self.pk() == s;
        self.i += y as usize;
        y
    }
    fn want(&mut self, s: &str) -> R<()> {
        if self.eat(s) {
            return Ok(());
        }
        let i = self.i.min(self.t.len());
        Err(format!("« {s} » attendu, « {} » lu après « {} »", self.pk(), self.t[i.saturating_sub(8)..i].join(" ")))
    }
    /// Type : nom et chevrons (« >> » en ferme deux).
    fn ty(&mut self) -> String {
        let mut s = self.next();
        let mut d = 0i32;
        while d > 0 || self.pk() == "<" {
            let t = self.next();
            match t.as_str() {
                "<" => d += 1,
                ">" => d -= 1,
                ">>" => d -= 2,
                "" => break,
                _ => {}
            }
            s += &t;
            if d <= 0 {
                break;
            }
        }
        s
    }
    fn attrs(&mut self) -> String {
        let mut s = String::new();
        while self.eat("@") {
            let _ = write!(s, "@{}", self.next());
            if self.eat("(") {
                s.push('(');
                while self.pk() != ")" && !self.pk().is_empty() {
                    s += &self.next();
                }
                self.i += 1;
                s.push(')');
            }
            s.push(' ');
        }
        s
    }
    fn atom(&mut self) -> R<Ex> {
        for u in ["-", "!", "~", "&"] {
            if self.eat(u) {
                return Ok(Ex::Un(op(u), Box::new(self.atom()?)));
            }
        }
        let c = self.pk().bytes().next().ok_or("fin du programme")?;
        let mut e = if self.eat("(") {
            let e = self.ex(1)?;
            self.want(")")?;
            e
        } else if c.is_ascii_digit() {
            let t = self.next();
            let v = t.strip_suffix('u').and_then(|n| match n.strip_prefix("0x") {
                Some(h) => u32::from_str_radix(h, 16).ok(),
                None => n.parse().ok(),
            });
            v.map_or(Ex::Num(t), |v| Ex::Val(Val::U(v)))
        } else if c.is_ascii_alphabetic() || c == b'_' {
            let id = if TEMPLATED.contains(&self.pk()) { self.ty() } else { self.next() };
            if self.eat("(") {
                let mut v = Vec::new();
                while !self.eat(")") {
                    v.push(self.ex(1)?);
                    if !self.eat(",") {
                        self.want(")")?;
                        break;
                    }
                }
                Ex::Call(id, v)
            } else {
                match id.as_str() {
                    "true" => Ex::Val(Val::B(true)),
                    "false" => Ex::Val(Val::B(false)),
                    _ => Ex::Id(id),
                }
            }
        } else {
            return Err(format!("expression inattendue : « {} »", self.pk()));
        };
        loop {
            if self.eat("[") {
                let i = self.ex(1)?;
                self.want("]")?;
                e = Ex::Index(Box::new(e), Box::new(i));
            } else if self.eat(".") {
                e = Ex::Member(Box::new(e), self.next());
            } else {
                return Ok(e);
            }
        }
    }
    fn ex(&mut self, min: u8) -> R<Ex> {
        let mut a = self.atom()?;
        loop {
            let p = prec(self.pk());
            if p == 0 || p < min {
                return Ok(a);
            }
            let o = op(&self.next());
            a = Ex::Bin(o, Box::new(a), Box::new(self.ex(p + 1)?));
        }
    }
    fn block(&mut self) -> R<Vec<St>> {
        self.want("{")?;
        let mut v = Vec::new();
        while !self.eat("}") {
            if self.i >= self.t.len() {
                return Err("accolade non fermée".into());
            }
            if !self.eat(";") {
                v.push(self.st()?);
            }
        }
        Ok(v)
    }
    /// Déclaration, affectation ou appel, sans le point-virgule.
    fn simple(&mut self) -> R<St> {
        if matches!(self.pk(), "let" | "var" | "const") {
            let (k, n) = (self.next(), self.next());
            let ty = if self.eat(":") { self.ty() } else { String::new() };
            let e = if self.eat("=") { Some(self.ex(1)?) } else { None };
            return Ok(St::Decl(k, n, ty, e));
        }
        let l = self.atom()?;
        let o = op(self.pk());
        match o {
            "++" | "--" => {
                self.i += 1;
                Ok(St::Set(l, o, None))
            }
            "=" | "+=" | "-=" | "*=" | "/=" | "%=" | "&=" | "|=" | "^=" | "<<=" | ">>=" => {
                self.i += 1;
                Ok(St::Set(l, o, Some(self.ex(1)?)))
            }
            _ => Ok(St::Call(l)),
        }
    }
    fn st(&mut self) -> R<St> {
        match self.pk() {
            "{" => Ok(St::Block(self.block()?)),
            "if" => {
                self.i += 1;
                let c = self.ex(1)?;
                let a = self.block()?;
                let b = if !self.eat("else") {
                    None
                } else if self.pk() == "if" {
                    Some(vec![self.st()?])
                } else {
                    Some(self.block()?)
                };
                Ok(St::If(c, a, b))
            }
            "switch" => {
                self.i += 1;
                let c = self.ex(1)?;
                self.want("{")?;
                let mut v = Vec::new();
                while !self.eat("}") {
                    let (mut sel, def) = (Vec::new(), self.eat("default"));
                    if !def {
                        self.want("case")?;
                        while !matches!(self.pk(), ":" | "{" | "") {
                            sel.push(self.ex(1)?);
                            self.eat(",");
                        }
                    }
                    self.eat(":");
                    v.push((sel, def, self.block()?));
                }
                Ok(St::Switch(c, v))
            }
            "for" => {
                self.i += 1;
                self.want("(")?;
                let a = if self.pk() == ";" { None } else { Some(Box::new(self.simple()?)) };
                self.want(";")?;
                let c = if self.pk() == ";" { None } else { Some(self.ex(1)?) };
                self.want(";")?;
                let u = if self.pk() == ")" { None } else { Some(Box::new(self.simple()?)) };
                self.want(")")?;
                Ok(St::For(a, c, u, self.block()?))
            }
            "while" | "loop" => Err("boucle non prévue".into()),
            "return" => {
                self.i += 1;
                let e = if self.pk() == ";" { None } else { Some(self.ex(1)?) };
                self.want(";")?;
                Ok(St::Return(e))
            }
            "break" | "continue" | "discard" => {
                let w = self.next();
                self.want(";")?;
                Ok(St::Word(w))
            }
            _ => {
                let s = self.simple()?;
                self.want(";")?;
                Ok(s)
            }
        }
    }
}

impl Source {
    pub fn parse(text: &str) -> R<Source> {
        let mut p = Parser { t: lex(text)?, i: 0 };
        let mut s = Source { raw: String::new(), consts: Vec::new(), overrides: Vec::new(), funcs: HashMap::new() };
        while p.i < p.t.len() {
            if p.eat(";") {
                continue;
            }
            let attrs = p.attrs();
            match p.pk() {
                "const" | "override" => {
                    let over = p.next() == "override";
                    let n = p.next();
                    let ty = if p.eat(":") { p.ty() } else { String::new() };
                    p.want("=")?;
                    let e = p.ex(1)?;
                    if over {
                        s.overrides.push((n, e));
                    } else {
                        s.consts.push((n, ty, e));
                    }
                }
                "fn" => {
                    p.i += 1;
                    let n = p.next();
                    p.want("(")?;
                    let mut params = Vec::new();
                    while !p.eat(")") {
                        let (a, n) = (p.attrs(), p.next());
                        p.want(":")?;
                        params.push((a, n, p.ty()));
                        p.eat(",");
                    }
                    let ret = if p.eat("->") { p.attrs() + &p.ty() } else { String::new() };
                    s.funcs.insert(n, Func { attrs, params, ret, body: p.block()? });
                }
                _ => {
                    // Structure, variable, `enable` : jusqu'au point-virgule ou à l'accolade fermante.
                    s.raw += &attrs;
                    loop {
                        let t = p.next();
                        s.raw += &t;
                        s.raw.push(' ');
                        if t == ";" || t == "}" || t.is_empty() {
                            break;
                        }
                    }
                    s.raw.push('\n');
                }
            }
        }
        Ok(s)
    }

    /// Texte du programme réduit aux points d'entrée `entries`, avec les réglages `set` (les autres `override`
    /// gardent leur valeur par défaut).
    pub fn reduce(&self, set: &[(&str, Val)], entries: &[&str]) -> R<String> {
        let mut r = Reduce { src: self, globals: HashMap::new(), done: HashMap::new(), out: String::new(), next: 0 };
        for (n, e) in &self.overrides {
            let v = match (set.iter().find(|s| s.0 == n), e) {
                (Some(s), _) => s.1,
                (None, Ex::Val(v)) => *v,
                _ => return Err(format!("réglage {n} : valeur par défaut non prévue")),
            };
            r.globals.insert(n.clone(), v);
        }
        let mut consts = String::new();
        for (n, ty, e) in &self.consts {
            match r.ex(e, &Vec::new())? {
                Ex::Val(v) if matches!(ty.as_str(), "" | "u32" | "bool") => {
                    r.globals.insert(n.clone(), v);
                }
                e => {
                    let _ = writeln!(consts, "const {n}{}{ty} = {};", if ty.is_empty() { "" } else { ": " }, show(&e));
                }
            }
        }
        for e in entries {
            if !self.funcs.contains_key(*e) {
                return Err(format!("point d'entrée {e} absent"));
            }
            r.func(e, &[])?;
        }
        let (on, rest): (Vec<&str>, Vec<&str>) = self.raw.lines().partition(|l| l.starts_with("enable"));
        Ok(format!("{}\n{}\n{consts}{}", on.join("\n"), rest.join("\n"), r.out))
    }
}

// --- Réduction ---

/// Noms visibles : Some, valeur connue ; None, déclaré mais inconnu (cache une constante de même nom).
type Env = Vec<HashMap<String, Option<Val>>>;

struct Reduce<'a> {
    src: &'a Source,
    globals: HashMap<String, Val>,
    /// Fonctions déjà réduites, par nom et arguments constants : nom donné, valeur si elle est connue.
    done: HashMap<(String, Vec<Option<(bool, u32)>>), (String, Option<Val>)>,
    out: String,
    next: u32,
}

/// Fonctions du langage sans effet.
const PURE: [&str; 20] = ["u32", "i32", "f32", "bool", "vec2", "vec3", "vec4", "bitcast", "select", "min", "max", "clamp", "abs", "floor", "fract", "round", "dot", "extractBits", "countLeadingZeros", "any"];

/// Sans effet : peut être retirée.
fn pure(e: &Ex) -> bool {
    match e {
        Ex::Num(_) | Ex::Val(_) | Ex::Id(_) => true,
        Ex::Call(n, a) => PURE.contains(&n.split('<').next().unwrap_or("")) && a.iter().all(pure),
        Ex::Index(a, b) | Ex::Bin(_, a, b) => pure(a) && pure(b),
        Ex::Member(a, _) | Ex::Un(_, a) => pure(a),
    }
}

/// Le bloc finit toujours par sortir : rien ne s'exécute après lui.
fn ends(b: &[St]) -> bool {
    match b.last() {
        Some(St::Return(_)) => true,
        Some(St::Word(w)) => w != "discard",
        Some(St::Block(b)) => ends(b),
        Some(St::If(_, a, Some(b))) => ends(a) && ends(b),
        _ => false,
    }
}

fn known(e: &Ex) -> Option<Val> {
    if let Ex::Val(v) = e {
        Some(*v)
    } else {
        None
    }
}

impl Reduce<'_> {
    fn find(&self, n: &str, env: &Env) -> Option<Val> {
        match env.iter().rev().find_map(|s| s.get(n)) {
            Some(v) => *v,
            None => self.globals.get(n).copied(),
        }
    }

    fn ex(&mut self, e: &Ex, env: &Env) -> R<Ex> {
        Ok(match e {
            Ex::Num(_) | Ex::Val(_) => e.clone(),
            Ex::Id(n) => self.find(n, env).map_or_else(|| e.clone(), Ex::Val),
            Ex::Index(a, b) => Ex::Index(Box::new(self.ex(a, env)?), Box::new(self.ex(b, env)?)),
            Ex::Member(a, m) => Ex::Member(Box::new(self.ex(a, env)?), m.clone()),
            Ex::Un(o, a) => match (*o, self.ex(a, env)?) {
                ("!", Ex::Val(Val::B(b))) => Ex::Val(Val::B(!b)),
                ("~", Ex::Val(Val::U(u))) => Ex::Val(Val::U(!u)),
                (o, a) => Ex::Un(o, Box::new(a)),
            },
            Ex::Bin(o, a, b) => return self.bin(o, a, b, env),
            Ex::Call(n, args) => {
                let args = args.iter().map(|a| self.ex(a, env)).collect::<R<Vec<_>>>()?;
                if let ("select", [f, t, Ex::Val(Val::B(c))]) = (n.as_str(), args.as_slice()) {
                    let (y, o) = if *c { (t, f) } else { (f, t) };
                    // (Un nombre sans type prendrait peut-être un autre type seul : gardé.)
                    if pure(o) && !matches!(y, Ex::Num(_)) {
                        return Ok(y.clone());
                    }
                }
                if !self.src.funcs.contains_key(n) {
                    return Ok(Ex::Call(n.clone(), args));
                }
                let (name, v) = self.func(n, &args)?;
                match v {
                    Some(v) if args.iter().all(pure) => Ex::Val(v),
                    // (Valeur connue mais arguments à effet : l'appel reste.)
                    _ => Ex::Call(name, args.into_iter().filter(|a| known(a).is_none()).collect()),
                }
            }
        })
    }

    fn bin(&mut self, o: &'static str, a: &Ex, b: &Ex, env: &Env) -> R<Ex> {
        let a = self.ex(a, env)?;
        // Calcul court : la partie droite n'est pas regardée si la gauche suffit.
        match (o, known(&a)) {
            ("&&", Some(Val::B(false))) | ("||", Some(Val::B(true))) => return Ok(a),
            ("&&", Some(Val::B(true))) | ("||", Some(Val::B(false))) => return self.ex(b, env),
            _ => {}
        }
        let b = self.ex(b, env)?;
        match (o, known(&a), known(&b)) {
            ("&&", _, Some(Val::B(false))) | ("||", _, Some(Val::B(true))) if pure(&a) => return Ok(b),
            ("&&", _, Some(Val::B(true))) | ("||", _, Some(Val::B(false))) => return Ok(a),
            (_, Some(Val::U(x)), Some(Val::U(y))) => {
                let v = match o {
                    "+" => Val::U(x.wrapping_add(y)),
                    "-" => Val::U(x.wrapping_sub(y)),
                    "*" => Val::U(x.wrapping_mul(y)),
                    "&" => Val::U(x & y),
                    "|" => Val::U(x | y),
                    "^" => Val::U(x ^ y),
                    "<<" if y < 32 => Val::U(x << y),
                    ">>" if y < 32 => Val::U(x >> y),
                    "/" if y != 0 => Val::U(x / y),
                    "%" if y != 0 => Val::U(x % y),
                    "==" => Val::B(x == y),
                    "!=" => Val::B(x != y),
                    "<" => Val::B(x < y),
                    ">" => Val::B(x > y),
                    "<=" => Val::B(x <= y),
                    ">=" => Val::B(x >= y),
                    _ => return Err(format!("calcul {x} {o} {y} impossible")),
                };
                return Ok(Ex::Val(v));
            }
            (_, Some(Val::B(x)), Some(Val::B(y))) if o == "==" || o == "!=" => return Ok(Ex::Val(Val::B((x == y) == (o == "==")))),
            _ => {}
        }
        Ok(Ex::Bin(o, Box::new(a), Box::new(b)))
    }

    /// Fonction réduite pour ces arguments : son nom, et sa valeur si elle ne fait que la rendre.
    fn func(&mut self, n: &str, args: &[Ex]) -> R<(String, Option<Val>)> {
        let consts: Vec<Option<Val>> = args.iter().map(known).collect();
        let key = (n.to_string(), consts.iter().map(|c| c.map(|v| if let Val::U(u) = v { (false, u) } else { (true, (v == Val::B(true)) as u32) })).collect::<Vec<_>>());
        if let Some(d) = self.done.get(&key) {
            return Ok(d.clone());
        }
        let f = &self.src.funcs[n];
        if !args.is_empty() && args.len() != f.params.len() {
            return Err(format!("{n} : {} arguments", args.len()));
        }
        let arg = |i: usize| consts.get(i).copied().flatten();
        let mut env = vec![f.params.iter().enumerate().map(|(i, p)| (p.1.clone(), arg(i))).collect()];
        let body = self.block(&f.body, &mut env)?;
        let value = match body.as_slice() {
            [St::Return(Some(Ex::Val(v)))] => Some(*v),
            _ => None,
        };
        let mut name = n.to_string();
        if consts.iter().any(|c| c.is_some()) {
            self.next += 1;
            let _ = write!(name, "_{}", self.next);
        }
        let params: Vec<String> = f.params.iter().enumerate().filter(|(i, _)| arg(*i).is_none()).map(|(_, p)| format!("{}{}: {}", p.0, p.1, p.2)).collect();
        let _ = write!(self.out, "{}fn {name}({})", f.attrs, params.join(", "));
        if !f.ret.is_empty() {
            let _ = write!(self.out, " -> {}", f.ret);
        }
        self.out.push(' ');
        put_block(&body, &mut self.out);
        self.out.push('\n');
        self.done.insert(key, (name.clone(), value));
        Ok((name, value))
    }

    fn block(&mut self, b: &[St], env: &mut Env) -> R<Vec<St>> {
        env.push(HashMap::new());
        let mut out = Vec::new();
        for s in b {
            self.st(s, env, &mut out)?;
            if ends(&out) {
                break;
            }
        }
        env.pop();
        Ok(out)
    }

    /// Bloc choisi d'une branche tranchée : à plat s'il ne déclare rien.
    fn taken(&mut self, b: &[St], env: &mut Env, out: &mut Vec<St>) -> R<()> {
        let b = self.block(b, env)?;
        if b.iter().any(|s| matches!(s, St::Decl(..))) {
            out.push(St::Block(b));
        } else {
            out.extend(b);
        }
        Ok(())
    }

    fn opt(&mut self, e: &Option<Ex>, env: &Env) -> R<Option<Ex>> {
        e.as_ref().map(|e| self.ex(e, env)).transpose()
    }

    fn st(&mut self, s: &St, env: &mut Env, out: &mut Vec<St>) -> R<()> {
        match s {
            St::Decl(k, n, ty, e) => {
                let e = self.opt(e, env)?;
                let v = if k == "var" { None } else { e.as_ref().and_then(known) };
                env.last_mut().unwrap().insert(n.clone(), v);
                if v.is_none() {
                    out.push(St::Decl(k.clone(), n.clone(), ty.clone(), e));
                }
            }
            St::Set(l, o, e) => {
                let l = self.ex(l, env)?;
                let e = self.opt(e, env)?;
                out.push(St::Set(l, o, e));
            }
            St::Call(e) => {
                let e = self.ex(e, env)?;
                if known(&e).is_none() {
                    out.push(St::Call(e));
                }
            }
            St::If(c, a, b) => match self.ex(c, env)? {
                Ex::Val(v) => {
                    if v == Val::B(true) {
                        self.taken(a, env, out)?;
                    } else if let Some(b) = b {
                        self.taken(b, env, out)?;
                    }
                }
                c => {
                    let a = self.block(a, env)?;
                    let b = b.as_ref().map(|b| self.block(b, env)).transpose()?;
                    out.push(St::If(c, a, b));
                }
            },
            St::Switch(c, cases) => {
                let c = self.ex(c, env)?;
                let mut v = Vec::new();
                for (sel, def, b) in cases {
                    v.push((sel.iter().map(|s| self.ex(s, env)).collect::<R<Vec<_>>>()?, *def, b));
                }
                if let Some(x) = known(&c) {
                    if v.iter().any(|c| c.0.iter().any(|s| known(s).is_none())) {
                        return Err("cas de switch non constant".into());
                    }
                    let hit = v.iter().find(|c| c.0.iter().any(|s| known(s) == Some(x))).or_else(|| v.iter().find(|c| c.1));
                    if let Some(&(_, _, b)) = hit {
                        self.taken(b, env, out)?;
                    }
                } else {
                    let mut w = Vec::new();
                    for (sel, def, b) in v {
                        w.push((sel, def, self.block(b, env)?));
                    }
                    out.push(St::Switch(c, w));
                }
            }
            St::For(a, c, u, b) => {
                env.push(HashMap::new());
                let (mut pre, mut post) = (Vec::new(), Vec::new());
                if let Some(a) = a {
                    self.st(a, env, &mut pre)?;
                }
                let c = self.opt(c, env)?;
                if let Some(u) = u {
                    self.st(u, env, &mut post)?;
                }
                let b = self.block(b, env)?;
                env.pop();
                out.push(St::For(pre.pop().map(Box::new), c, post.pop().map(Box::new), b));
            }
            St::Return(e) => out.push(St::Return(self.opt(e, env)?)),
            St::Word(_) => out.push(s.clone()),
            St::Block(b) => {
                let b = self.block(b, env)?;
                out.push(St::Block(b));
            }
        }
        Ok(())
    }
}

// --- Écriture ---

fn show(e: &Ex) -> String {
    match e {
        Ex::Num(n) | Ex::Id(n) => n.clone(),
        Ex::Val(Val::U(u)) => format!("{u}u"),
        Ex::Val(Val::B(b)) => b.to_string(),
        Ex::Call(n, a) => format!("{n}({})", a.iter().map(show).collect::<Vec<_>>().join(", ")),
        Ex::Index(a, i) => format!("{}[{}]", show(a), show(i)),
        Ex::Member(a, m) => format!("{}.{m}", show(a)),
        Ex::Un(o, a) => format!("({o}{})", show(a)),
        Ex::Bin(o, a, b) => format!("({} {o} {})", show(a), show(b)),
    }
}

fn put_block(b: &[St], o: &mut String) {
    o.push_str("{\n");
    for s in b {
        put(s, o);
        o.push_str(if matches!(s, St::Decl(..) | St::Set(..) | St::Call(_)) { ";\n" } else { "\n" });
    }
    o.push('}');
}

fn put(s: &St, o: &mut String) {
    match s {
        St::Decl(k, n, ty, e) => {
            let _ = write!(o, "{k} {n}{}{ty}", if ty.is_empty() { "" } else { ": " });
            if let Some(e) = e {
                let _ = write!(o, " = {}", show(e));
            }
        }
        St::Set(l, p, e) => {
            let _ = write!(o, "{} {p} {}", show(l), e.as_ref().map_or(String::new(), show));
        }
        St::Call(e) => o.push_str(&show(e)),
        St::If(c, a, b) => {
            let _ = write!(o, "if {} ", show(c));
            put_block(a, o);
            if let Some(b) = b {
                o.push_str(" else ");
                put_block(b, o);
            }
        }
        St::Switch(c, v) => {
            let _ = writeln!(o, "switch {} {{", show(c));
            for (sel, def, b) in v {
                if *def {
                    o.push_str("default: ");
                } else {
                    let _ = write!(o, "case {}: ", sel.iter().map(show).collect::<Vec<_>>().join(", "));
                }
                put_block(b, o);
                o.push('\n');
            }
            o.push('}');
        }
        St::For(a, c, u, b) => {
            o.push_str("for (");
            if let Some(a) = a {
                put(a, o);
            }
            let _ = write!(o, "; {}; ", c.as_ref().map_or(String::new(), show));
            if let Some(u) = u {
                put(u, o);
            }
            o.push_str(") ");
            put_block(b, o);
        }
        St::Return(e) => {
            let _ = write!(o, "return {};", e.as_ref().map_or(String::new(), show));
        }
        St::Word(w) => {
            let _ = write!(o, "{w};");
        }
        St::Block(b) => put_block(b, o),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: &str = "
override A: u32 = 3u; override H: bool = false;
const K: u32 = 2u; const F: f32 = 1.5;
struct Q { v: vec4<u32>, }
@group(0) @binding(0) var<storage, read_write> o: array<u32>;
var<private> n: u32;
fn side(x: u32) -> bool { n += x; return true; }
fn pick(i: u32) -> u32 { switch i { case 0u: { return A; } case 1u, 2u: { return A * 2u; } default: { return 9u; } } }
fn f(s: u32, c: u32) -> u32 {
    let m = pick(c);
    if m == 6u { let z = o[s]; return z + m; } else if m > 7u { n = 1u; }
    let A = s;
    return A + 1u;
}
@compute @workgroup_size(1)
fn main() {
    if H && side(1u) { o[9] = 1u; }
    if side(2u) && H { o[8] = 1u; }
    for (var i = 0u; i < 4u; i++) { o[i] = f(i, 0u) + f(i, K) + f(i, 5u); }
    o[4] = select(1u, 2u, pick(0u) == 3u) + u32(F) + ((7u & ~1u) >> 1u);
}";

    #[test]
    fn reduit() {
        let s = Source::parse(P).unwrap();
        let t = s.reduce(&[("A", Val::U(3))], &["main"]).unwrap();
        // Branches tranchées, appels à effet gardés, constantes cachées par un nom local respectées.
        assert!(!t.contains("o[9]") && t.contains("fn side_") && t.contains("o[8]"), "{t}");
        assert!(t.contains("(z + 6u)") && t.contains("(A + 1u)") && !t.contains("= pick"), "{t}");
        assert!(t.contains("o[4] = ((2u + u32(F)) + 3u)"), "{t}");
        assert_eq!(t.matches("fn f_").count(), 3, "{t}");
        assert!(Source::parse("fn a() { while true { } }").is_err());
    }
}
