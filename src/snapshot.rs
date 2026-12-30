//! Headless frame dump: render the playfield to a PNG without opening a window.
//!
//! Exists so rendering can be *verified* rather than assumed. A window that opens
//! proves nothing about whether the right pixels landed; this writes an actual image
//! that can be inspected, and later diffed for regressions.

use vectorio_render::{Renderer, SoftRenderer};

/// Write a framebuffer as an 8-bit RGB PNG.
///
/// Hand-rolled rather than pulling in an image crate: the format is small enough
/// (signature, IHDR, IDAT with zlib-stored deflate blocks, IEND) that a dependency
/// would cost more than the code it replaces.
pub fn write_png(path: &str, width: u32, height: u32, pixels: &[u32]) -> std::io::Result<()> {
    use std::io::Write;

    let mut file = std::fs::File::create(path)?;

    // PNG signature.
    file.write_all(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A])?;

    // IHDR: width, height, bit depth 8, colour type 2 (truecolor).
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(2); // colour type: RGB
    ihdr.extend_from_slice(&[0, 0, 0]); // compression, filter, interlace
    write_chunk(&mut file, b"IHDR", &ihdr)?;

    // IDAT: raw scanlines, each prefixed with a filter byte (0 = none).
    let mut raw = Vec::with_capacity((width as usize * 3 + 1) * height as usize);
    for y in 0..height {
        raw.push(0u8); // no filtering
        for x in 0..width {
            let p = pixels[(y * width + x) as usize];
            raw.push(((p >> 16) & 0xFF) as u8);
            raw.push(((p >> 8) & 0xFF) as u8);
            raw.push((p & 0xFF) as u8);
        }
    }
    write_chunk(&mut file, b"IDAT", &zlib_store(&raw))?;

    // IEND: end of stream.
    write_chunk(&mut file, b"IEND", &[])?;
    Ok(())
}

/// Write a length-prefixed, CRC-checked PNG chunk.
fn write_chunk(file: &mut std::fs::File, kind: &[u8; 4], data: &[u8]) -> std::io::Result<()> {
    use std::io::Write;

    file.write_all(&(data.len() as u32).to_be_bytes())?;

    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(kind);
    crc_input.extend_from_slice(data);

    file.write_all(&crc_input)?;
    file.write_all(&crc32(&crc_input).to_be_bytes())?;
    Ok(())
}

/// Standard CRC-32 (polynomial 0xEDB88320), as used by PNG.
fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for i in 0..256u32 {
        let mut c = i;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        table[i as usize] = c;
    }

    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc = table[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc ^ 0xFFFF_FFFF
}

/// Wrap raw bytes in a zlib stream using *stored* (uncompressed) deflate blocks.
///
/// Stored blocks skip compression entirely, which is the right trade here: this runs
/// once for a debug snapshot, and correctness matters far more than file size.
fn zlib_store(data: &[u8]) -> Vec<u8> {
    const MAX_BLOCK: usize = 65535;

    let mut out = Vec::with_capacity(data.len() / MAX_BLOCK + 2 + data.len());
    // zlib header: deflate, 32K window, no preset dictionary.
    out.push(0x78);
    out.push(0x01);

    if data.is_empty() {
        out.push(0x01); // final block, stored, zero length
        out.extend_from_slice(&[0x00, 0x00, 0xFF, 0xFF]);
    } else {
        let mut offset = 0;
        while offset < data.len() {
            let len = (data.len() - offset).min(MAX_BLOCK);
            let final_block = offset + len >= data.len();

            // Block header: BFINAL, then BTYPE=00 for stored.
            out.push(if final_block { 1 } else { 0 });
            // Pad to a byte boundary, then length and its one's complement.
            out.push(0x00);
            out.extend_from_slice(&(len as u16).to_le_bytes());
            let nlen = !(len as u16);
            out.extend_from_slice(&nlen.to_le_bytes());
            out.extend_from_slice(&data[offset..offset + len]);

            offset += len;
        }
    }

    // Adler-32 checksum over the uncompressed data.
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in data {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    out.extend_from_slice(&((b << 16) | a).to_be_bytes());
    out
}

/// Render the playfield headlessly and write it to `path`.
///
/// Calls the same [`crate::app::draw_scene`] the window uses, so this is a faithful
/// picture of what the game actually shows rather than a parallel reimplementation
/// that could drift out of sync.
pub fn dump_frame(path: &str, width: u32, height: u32) -> std::io::Result<()> {
    use crate::app::{draw_scene, world_radius};
    use vectorio_core::GameState;

    let game = GameState::new(42);

    let mut renderer = SoftRenderer::new(width, height, world_radius(&game.grid));
    draw_scene(&game, &mut renderer);
    renderer.present();

    let (w, h) = renderer.size();
    write_png(path, w, h, renderer.framebuffer())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_known_vectors() {
        // Standard check values for the PNG CRC-32 implementation.
        assert_eq!(crc32(b""), 0x0000_0000);
        assert_eq!(crc32(b"a"), 0xE8B7_BE43);
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn zlib_store_produces_a_valid_header_and_checksum() {
        let data = b"hello world";
        let out = zlib_store(data);
        assert_eq!(out[0], 0x78, "zlib header byte");
        // Adler-32 must be the last four bytes.
        let len = out.len();
        let stored = u32::from_be_bytes([out[len - 4], out[len - 3], out[len - 2], out[len - 1]]);
        let mut a = 1u32;
        let mut b = 0u32;
        for &byte in data {
            a = (a + byte as u32) % 65521;
            b = (b + a) % 65521;
        }
        assert_eq!(stored, (b << 16) | a);
    }

    #[test]
    fn zlib_store_handles_empty_input() {
        let out = zlib_store(b"");
        assert!(!out.is_empty());
        assert_eq!(out[0], 0x78);
    }

    #[test]
    fn png_dump_writes_a_file_with_signature() {
        let path = std::env::temp_dir().join("vectorio_snapshot_test.png");
        let path_str = path.to_string_lossy().to_string();

        // A trivial 4x4 all-black frame.
        let pixels = vec![0u32; 16];
        write_png(&path_str, 4, 4, &pixels).expect("write png");

        let contents = std::fs::read(&path).expect("read back");
        assert_eq!(&contents[0..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        // Must contain the expected chunk markers.
        let text = String::from_utf8_lossy(&contents);
        assert!(text.contains("IHDR"));
        assert!(text.contains("IEND"));

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn dump_frame_renders_a_nonempty_image() {
        let path = std::env::temp_dir().join("vectorio_dump_test.png");
        let path_str = path.to_string_lossy().to_string();

        dump_frame(&path_str, 320, 240).expect("dump frame");

        let contents = std::fs::read(&path).expect("read back");
        assert!(contents.len() > 100, "PNG should have real content");
        assert_eq!(&contents[0..4], &[0x89, b'P', b'N', b'G']);

        let _ = std::fs::remove_file(&path);
    }
}