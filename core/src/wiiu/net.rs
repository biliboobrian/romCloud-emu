//! nsysnet : aucun réseau ; seules les liaisons à l'intérieur du programme fonctionnent (serveur et client du même jeu).
use std::collections::{BTreeMap, VecDeque};

use super::os::*;

#[derive(Default)]
struct Socket {
    port: u16,
    listening: bool,
    pending: VecDeque<u32>,
    peer: u32,
    input: VecDeque<u8>,
    closed: bool,
}
#[derive(Default)]
pub struct Net {
    sockets: BTreeMap<u32, Socket>,
    next: u32,
    err: u32,
}

const OK: u32 = 0;
const WOULD_BLOCK: u32 = 6;
const REFUSED: u32 = 7;
const BAD: u32 = 3;
const FAIL: u32 = u32::MAX;

impl Net {
    fn fail(&mut self, e: u32) -> u32 {
        self.err = e;
        FAIL
    }
    fn add(&mut self) -> u32 {
        self.next += 1;
        let h = 2 + self.next % 1000;
        self.sockets.insert(h, Socket::default());
        h
    }
    fn readable(&self, h: u32) -> bool {
        self.sockets.get(&h).is_some_and(|s| !s.pending.is_empty() || !s.input.is_empty() || s.closed)
    }
}

fn send(os: &mut Os) {
    let (h, p, n) = (os.a(0), os.a(1), os.a(2));
    let d = os.mem.bytes(p, n).to_vec();
    let peer = os.net.sockets.get(&h).map_or(0, |s| s.peer);
    let r = match os.net.sockets.get_mut(&peer) {
        Some(s) if s.input.len() < 1 << 20 => {
            s.input.extend(d);
            n
        }
        Some(_) => os.net.fail(WOULD_BLOCK),
        None => os.net.fail(REFUSED),
    };
    os.ret(r)
}
fn recv(os: &mut Os) {
    let (h, p, n, f) = (os.a(0), os.a(1), os.a(2), os.a(3));
    let r = match os.net.sockets.get_mut(&h) {
        None => os.net.fail(BAD),
        Some(s) if s.input.is_empty() => {
            if s.closed {
                0
            } else {
                os.net.fail(WOULD_BLOCK)
            }
        }
        Some(s) => {
            let k = (n as usize).min(s.input.len());
            // MSG_PEEK (2) : les octets restent.
            let d: Vec<u8> = if f & 2 != 0 { s.input.iter().take(k).copied().collect() } else { s.input.drain(..k).collect() };
            os.mem.put(p, &d);
            k as u32
        }
    };
    os.ret(r)
}
fn connect(os: &mut Os) {
    let (h, a) = (os.a(0), os.a(1));
    let port = os.mem.r16(a + 2);
    let server = os.net.sockets.iter().find(|s| s.1.listening && s.1.port == port).map(|s| *s.0);
    let r = match server {
        Some(k) if os.net.sockets.contains_key(&h) => {
            let c = os.net.add();
            os.net.sockets.get_mut(&c).unwrap().peer = h;
            os.net.sockets.get_mut(&h).unwrap().peer = c;
            os.net.sockets.get_mut(&k).unwrap().pending.push_back(c);
            OK
        }
        _ => os.net.fail(REFUSED),
    };
    os.ret(r)
}
fn close(os: &mut Os) {
    let h = os.a(0);
    let peer = os.net.sockets.remove(&h).map_or(0, |s| s.peer);
    if let Some(s) = os.net.sockets.get_mut(&peer) {
        s.closed = true;
        s.peer = 0;
    }
    os.ret(OK)
}
/// Ensembles de 32 descripteurs : lecture et écriture.
fn select(os: &mut Os) {
    let (r, w, e) = (os.a(1), os.a(2), os.a(3));
    let mut n = 0;
    for (p, write) in [(r, false), (w, true)] {
        if p != 0 {
            let m = os.mem.r32(p);
            let k = (0..32).filter(|&i| m >> i & 1 != 0 && if write { os.net.sockets.get(&i).is_some_and(|s| s.peer != 0) } else { os.net.readable(i) }).fold(0, |a, i| a | 1 << i);
            n += (k as u32).count_ones();
            os.mem.w32(p, k);
        }
    }
    if e != 0 {
        os.mem.w32(e, 0);
    }
    os.ret(n)
}

const ZERO: Hle = |os| os.ret(0);
const FAILS: Hle = |os| {
    let r = os.net.fail(BAD);
    os.ret(r)
};

pub const TABLE: &[(&str, &str, Hle)] = &[
    ("nsysnet", "socket_lib_init", ZERO),
    ("nsysnet", "socket_lib_finish", ZERO),
    ("nsysnet", "set_multicast_state", ZERO),
    ("nsysnet", "socketlasterr", |os| {
        let e = os.net.err;
        os.ret(e)
    }),
    ("nsysnet", "socket", |os| {
        let h = os.net.add();
        os.ret(h)
    }),
    ("nsysnet", "bind", |os| {
        let (h, a) = (os.a(0), os.a(1));
        let p = os.mem.r16(a + 2);
        let r = match os.net.sockets.get_mut(&h) {
            Some(s) => {
                s.port = p;
                OK
            }
            None => os.net.fail(BAD),
        };
        os.ret(r)
    }),
    ("nsysnet", "listen", |os| {
        let h = os.a(0);
        let r = match os.net.sockets.get_mut(&h) {
            Some(s) => {
                s.listening = true;
                OK
            }
            None => os.net.fail(BAD),
        };
        os.ret(r)
    }),
    ("nsysnet", "accept", |os| {
        let (h, a) = (os.a(0), os.a(1));
        let r = match os.net.sockets.get_mut(&h).map(|s| s.pending.pop_front()) {
            Some(Some(c)) => c,
            Some(None) => os.net.fail(WOULD_BLOCK),
            None => os.net.fail(BAD),
        };
        if a != 0 && r != FAIL {
            os.mem.w32(a, 2 << 16);
            os.mem.w32(a + 4, 0x7F00_0001);
        }
        os.ret(r)
    }),
    ("nsysnet", "connect", connect),
    ("nsysnet", "send", send),
    ("nsysnet", "sendto", FAILS),
    ("nsysnet", "recv", recv),
    ("nsysnet", "recvfrom", |os| {
        let r = os.net.fail(WOULD_BLOCK);
        os.ret(r)
    }),
    ("nsysnet", "select", select),
    ("nsysnet", "shutdown", ZERO),
    ("nsysnet", "socketclose", close),
    ("nsysnet", "setsockopt", ZERO),
    ("nsysnet", "getsockopt", |os| {
        os.mem.w32(os.a(3), 0);
        os.ret(0)
    }),
    ("nsysnet", "getsockname", FAILS),
    ("nsysnet", "getpeername", |os| {
        let (h, a) = (os.a(0), os.a(1));
        let r = match os.net.sockets.get(&h) {
            Some(s) if s.peer != 0 => OK,
            _ => os.net.fail(17),
        };
        if r == OK && a != 0 {
            os.mem.w32(a, 2 << 16);
            os.mem.w32(a + 4, 0x7F00_0001);
        }
        os.ret(r)
    }),
    ("nsysnet", "getaddrinfo", |os| os.ret(0xFE)),
    ("nsysnet", "freeaddrinfo", |_| {}),
];
