//! Son : waveOut (16 bits stéréo), un tampon par image envoyé dans une file. La quantité encore à jouer
//! sert à régler la cadence de l'émulation (voir main.rs).
use windows_sys::Win32::Media::Audio::*;

const MAX_BUFFERS: usize = 64;

struct Buf {
    hdr: WAVEHDR,
    data: Vec<i16>,
    queued: bool,
}

pub struct Audio {
    h: HWAVEOUT,
    pub rate: u32,
    bufs: Vec<Box<Buf>>,
    /// Échantillons perdus (file pleine).
    pub dropped: u64,
}

impl Audio {
    pub fn open(rate: u32) -> Option<Audio> {
        let fmt = WAVEFORMATEX {
            wFormatTag: WAVE_FORMAT_PCM as u16,
            nChannels: 2,
            nSamplesPerSec: rate,
            nAvgBytesPerSec: rate * 4,
            nBlockAlign: 4,
            wBitsPerSample: 16,
            cbSize: 0,
        };
        let mut h: HWAVEOUT = std::ptr::null_mut();
        let r = unsafe { waveOutOpen(&mut h, WAVE_MAPPER, &fmt, 0, 0, CALLBACK_NULL) };
        (r == 0).then(|| Audio { h, rate, bufs: Vec::new(), dropped: 0 })
    }

    fn done(b: &Buf) -> bool {
        // dwFlags est écrit par le pilote.
        // WAVEHDR est déclaré « packed » : lecture de l'octet bas (WHDR_DONE = bit 0).
        let p = std::ptr::addr_of!(b.hdr.dwFlags) as *const u8;
        unsafe { std::ptr::read_volatile(p) as u32 & WHDR_DONE != 0 }
    }

    fn recycle(&mut self) {
        let h = self.h;
        for b in self.bufs.iter_mut() {
            if b.queued && Self::done(b) {
                unsafe { waveOutUnprepareHeader(h, &mut b.hdr, std::mem::size_of::<WAVEHDR>() as u32) };
                b.queued = false;
            }
        }
    }

    /// Paires d'échantillons (gauche, droite) encore à jouer.
    pub fn queued(&mut self) -> usize {
        self.recycle();
        self.bufs.iter().filter(|b| b.queued).map(|b| b.data.len() / 2).sum()
    }

    /// Échantillons stéréo entrelacés ajoutés à la file.
    pub fn push(&mut self, samples: &[i16]) {
        if samples.len() < 2 {
            return;
        }
        self.recycle();
        let idx = match self.bufs.iter().position(|b| !b.queued) {
            Some(i) => i,
            None if self.bufs.len() < MAX_BUFFERS => {
                self.bufs.push(Box::new(Buf { hdr: WAVEHDR::default(), data: Vec::new(), queued: false }));
                self.bufs.len() - 1
            }
            None => {
                self.dropped += samples.len() as u64 / 2;
                return;
            }
        };
        let h = self.h;
        let b = &mut self.bufs[idx];
        b.data.clear();
        b.data.extend_from_slice(&samples[..samples.len() & !1]);
        b.hdr = WAVEHDR::default();
        b.hdr.lpData = b.data.as_mut_ptr() as *mut u8;
        b.hdr.dwBufferLength = (b.data.len() * 2) as u32;
        let size = std::mem::size_of::<WAVEHDR>() as u32;
        unsafe {
            if waveOutPrepareHeader(h, &mut b.hdr, size) == 0 && waveOutWrite(h, &mut b.hdr, size) == 0 {
                b.queued = true;
            }
        }
    }

    /// File vidée (pause, changement de jeu).
    pub fn reset(&mut self) {
        unsafe { waveOutReset(self.h) };
        self.recycle();
    }
}

impl Drop for Audio {
    fn drop(&mut self) {
        self.reset();
        unsafe { waveOutClose(self.h) };
    }
}
