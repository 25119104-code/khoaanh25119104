#!/usr/bin/env python3
# ============================================================
# tinh_kha_thi.py — Đề tài 5: tính khả thi của 2 context thử nghiệm trên Tang Nano 1K
# ============================================================
# Bản NHÁP để trao đổi với Thầy, chưa phải thiết kế chốt. Script làm 4 việc:
#   1. Định nghĩa định dạng context v0: 8 từ 16 bit = 16 byte.
#   2. Tính cho từng context: kích thước đầu ra, số byte từng vùng nhớ, số MAC, số chu kỳ (ước lượng).
#   3. Kiểm context: hợp lệ hay lỗi gì (mỗi lỗi một mã).
#   4. Mã hoá context ra 8 từ hex (dạng sẽ nạp vào phần cứng).
#   5. Tính bề rộng accumulator cần cho trường hợp xấu nhất.
# Chỉ dùng thư viện chuẩn. Chạy: python3 tinh_kha_thi.py
# ============================================================

# ---------- Giới hạn phần cứng (Tang Nano 1K, GW1NZ-1) ----------
SO_KHOI_BSRAM = 4            # 4 khối BSRAM 18 Kbit
BYTE_MOI_KHOI = 2048         # mỗi khối dùng kiểu 2K × 9 bit, lưu byte được 2.048 byte
BO_NHO = SO_KHOI_BSRAM * BYTE_MOI_KHOI   # 8.192 byte cho dữ liệu + trọng số + bias + đầu ra
F_CLK = 27e6                 # thạch anh 27 MHz trên board
HW_MAX = 32                  # H, W tối đa phần cứng hỗ trợ (bộ đếm 6 bit)
KENH_MAX = 16                # IC, OC tối đa
BIAS_BIT = 23                # bias lưu 4 byte nhưng phải nằm trong 23 bit có dấu (chương trình sinh dữ liệu kiểm)
UART_BAUD = 115200           # nếu nạp qua UART 8N1: 10 bit / byte

MAGIC, VER = 0xC, 0
MA_K = {1: 0, 3: 1}          # mã trường K (2 bit): 2, 3 để dự trữ
MA_S = {1: 0, 2: 1}          # mã trường S (2 bit): 2, 3 để dự trữ


def kich_thuoc_ra(h, k, s, p):
    """H_out = floor((H + 2P − K) / S) + 1. S chỉ là 1 hoặc 2 nên phần cứng chia bằng dịch bit."""
    return (h + 2 * p - k) // s + 1


def vung(ctx):
    """Trả về 4 vùng nhớ (tên, địa chỉ đầu, số byte) mà context dùng."""
    ho = kich_thuoc_ra(ctx["H"], ctx["K"], ctx["S"], ctx["P"])
    wo = kich_thuoc_ra(ctx["W"], ctx["K"], ctx["S"], ctx["P"])
    return ho, wo, [
        ("IN",  ctx["IN_BASE"],  ctx["IC"] * ctx["H"] * ctx["W"]),
        ("W",   ctx["W_BASE"],   ctx["OC"] * ctx["IC"] * ctx["K"] * ctx["K"]),
        ("B",   ctx["B_BASE"],   ctx["OC"] * 4),                 # bias int32, 4 byte
        ("OUT", ctx["OUT_BASE"], ctx["OC"] * max(ho, 0) * max(wo, 0)),
    ]


def checksum(tu7, byte_cao_tu7):
    """XOR 15 byte: 14 byte của từ 0–6 và byte cao của từ 7 (chứa SHIFT), để SHIFT hỏng cũng bị bắt."""
    cs = byte_cao_tu7
    for t in tu7:
        cs ^= (t >> 8) ^ (t & 0xFF)
    return cs


def ma_hoa(ctx, sua_checksum=None):
    """Mã hoá context thành 8 từ 16 bit. Từ 7: [15:11] SHIFT, [10:8] dự trữ = 0, [7:0] checksum."""
    w0 = (ctx.get("MAGIC", MAGIC) << 12) | (VER << 10) | (ctx.get("OP", 0) << 8) \
        | (ctx.get("MA_K", MA_K.get(ctx["K"], 3)) << 6) \
        | (ctx.get("MA_S", MA_S.get(ctx["S"], 3)) << 4) \
        | (ctx["P"] << 3) | (ctx.get("RELU", 1) << 2) | (ctx.get("LAST", 0) << 1)
    tu = [w0,
          (ctx["IC"] << 8) | ctx["OC"],
          (ctx["H"] << 8) | ctx["W"],
          ctx["IN_BASE"], ctx["W_BASE"], ctx["B_BASE"], ctx["OUT_BASE"]]
    cao = (ctx.get("SHIFT", 0) << 11) >> 8          # byte cao của từ 7
    cs = checksum(tu, cao) if sua_checksum is None else sua_checksum
    tu.append((cao << 8) | cs)
    return tu


def kiem(tu):
    """Kiểm 8 từ context theo đúng thứ tự phần cứng sẽ kiểm. Trả về (mã lỗi, mô tả)."""
    w0, w1, w2, ib, wb, bb, ob, w7 = tu
    if (w0 >> 12) != MAGIC or ((w0 >> 10) & 3) != VER:
        return "E1", "sai MAGIC/phiên bản"
    if checksum(tu[:7], w7 >> 8) != (w7 & 0xFF):
        return "E2", "sai checksum (context bị hỏng khi nạp)"
    if ((w0 >> 8) & 3) != 0:
        return "E3", "loại lớp (OP) chưa hỗ trợ"
    mk, ms = (w0 >> 6) & 3, (w0 >> 4) & 3
    if mk > 1 or ms > 1:
        return "E4", "mã K hoặc S nằm trong vùng dự trữ"
    k, s, p = (1, 3)[mk], (1, 2)[ms], (w0 >> 3) & 1
    ic, oc, h, w = w1 >> 8, w1 & 0xFF, w2 >> 8, w2 & 0xFF
    if not (1 <= ic <= KENH_MAX and 1 <= oc <= KENH_MAX and 1 <= h <= HW_MAX and 1 <= w <= HW_MAX):
        return "E5", "IC/OC/H/W bằng 0 hoặc vượt giới hạn phần cứng"
    ctx = dict(IC=ic, OC=oc, H=h, W=w, K=k, S=s, P=p, IN_BASE=ib, W_BASE=wb, B_BASE=bb, OUT_BASE=ob)
    ho, wo, vs = vung(ctx)
    if ho < 1 or wo < 1:
        return "E6", "kích thước đầu ra ≤ 0"
    for ten, dau, n in vs:
        if dau + n > BO_NHO:
            return "E7", f"vùng {ten} vượt bộ nhớ ({dau:#06x} + {n} > {BO_NHO})"
    _, o_dau, o_n = vs[3]
    for ten, dau, n in vs[:3]:
        if dau < o_dau + o_n and o_dau < dau + n:
            return "E8", f"vùng OUT chồng lên vùng {ten}"
    return "OK", f"hợp lệ, đầu ra {oc}×{ho}×{wo}"


def chu_ky(ctx):
    """ƯỚC LƯỢNG số chu kỳ cho 2 phương án datapath (mô hình đơn giản, chưa có RTL)."""
    ho, wo, _ = vung(ctx)
    diem = ctx["OC"] * ho * wo
    mac = diem * ctx["IC"] * ctx["K"] * ctx["K"]
    phu = 6                  # mỗi điểm ra: 4 chu kỳ đọc bias 4 byte + 2 chu kỳ requantize/ghi
    song_song = mac + diem * phu         # 1 bộ nhân 8×8, 1 MAC/chu kỳ (có pipeline)
    tuan_tu = mac * 9 + diem * phu       # bộ nhân dịch-cộng: 8 chu kỳ/tích + 1 chu kỳ cộng
    return diem, mac, song_song, tuan_tu


# ---------- Hai context thử nghiệm chạy nối tiếp: A rồi B đọc đầu ra của A ----------
A = dict(TEN="A (lớp 1)", IC=1, OC=4, H=8, W=8, K=3, S=1, P=1, SHIFT=7,
         IN_BASE=0x0000, W_BASE=0x0040, B_BASE=0x0070, OUT_BASE=0x0100)
B = dict(TEN="B (lớp 2)", IC=4, OC=4, H=8, W=8, K=3, S=2, P=1, SHIFT=8, LAST=1,
         IN_BASE=0x0100, W_BASE=0x0200, B_BASE=0x02A0, OUT_BASE=0x0300)   # IN_B = OUT_A
# Tuỳ chọn: conv1 thật của SmallCNN (project MNIST), bản đồ nhớ riêng
C = dict(TEN="C (conv1 SmallCNN)", IC=1, OC=8, H=28, W=28, K=3, S=1, P=1, SHIFT=0, LAST=1,
         IN_BASE=0x0000, W_BASE=0x0310, B_BASE=0x0360, OUT_BASE=0x0380)

# ---------- Context lỗi: mỗi cái sai đúng một chỗ ----------
LOI = [
    ("L1 K = 5",                 dict(A, MA_K=2), None),
    ("L2 S = 3",                 dict(A, MA_S=2), None),
    ("L3 H = 0",                 dict(A, H=0), None),
    ("L4 OUT chồng lên IN",      dict(A, OUT_BASE=0x0020), None),
    ("L5 checksum sai",          A, 0x00),
    ("L6 C đặt chung bản đồ A/B", dict(C, IN_BASE=0x0400, W_BASE=0x0720, B_BASE=0x0770, OUT_BASE=0x0800), None),
    ("L7 IC = 17 (vượt giới hạn)", dict(A, IC=17), None),
    ("L8 MAGIC sai",             dict(A, MAGIC=0x3), None),
    ("L9 OP = 1 (pool, chưa có)", dict(A, OP=1), None),
    ("L10 H = 2, P = 0 (H < K)", dict(A, H=2, P=0), None),
    # SHIFT lật 1 bit khi nạp, checksum vẫn là của A gốc → phải ra E2 (checksum có phủ SHIFT)
    ("L11 SHIFT lật 1 bit khi nạp", dict(A, SHIFT=A["SHIFT"] ^ 1), None),
]


def bit_co_dau(lo, hi):
    """Số bit có dấu nhỏ nhất chứa được mọi giá trị trong [lo, hi]."""
    w = 1
    while not (-(1 << (w - 1)) <= lo and hi <= (1 << (w - 1)) - 1):
        w += 1
    return w


TICH_MIN, TICH_MAX = -128 * 127, -128 * -128     # tích int8 × int8: [−16.256, 16.384]


def in_context(ctx):
    ho, wo, vs = vung(ctx)
    diem, mac, ss, tt = chu_ky(ctx)
    tu = ma_hoa(ctx)
    print(f"\n### Context {ctx['TEN']}")
    print(f"IC={ctx['IC']} OC={ctx['OC']} H×W={ctx['H']}×{ctx['W']} K={ctx['K']} S={ctx['S']} P={ctx['P']}"
          f"  →  đầu ra {ctx['OC']}×{ho}×{wo} = {diem} điểm")
    for ten, dau, n in vs:
        print(f"  vùng {ten:<3} {dau:#06x} – {dau + n - 1:#06x}  ({n} byte)")
    tong = sum(n for _, _, n in vs)
    print(f"  tổng {tong} byte = {100 * tong / BO_NHO:.1f}% của {BO_NHO} byte BSRAM")
    print(f"  MAC = {mac}")
    print(f"  ước lượng: 1 MAC song song {ss} chu kỳ = {ss / F_CLK * 1e6:.1f} µs;"
          f" MAC dịch-cộng {tt} chu kỳ = {tt / F_CLK * 1e6:.1f} µs (ở 27 MHz)")
    print(f"  mã hoá 8 từ: {' '.join(f'{t:04X}' for t in tu)}")
    print(f"  kiểm: {' — '.join(kiem(tu))}")
    nap = 16 * 10 / UART_BAUD
    du_lieu = vs[1][2] + vs[2][2] + (vs[0][2] if ctx is not B else 0)
    print(f"  nạp context qua UART {UART_BAUD} baud: {nap * 1e3:.2f} ms;"
          f" nạp dữ liệu cần thiết ({du_lieu} byte): {du_lieu * 10 / UART_BAUD * 1e3:.1f} ms")
    return tong


if __name__ == "__main__":
    print(f"Bộ nhớ: {SO_KHOI_BSRAM} khối BSRAM × {BYTE_MOI_KHOI} byte = {BO_NHO} byte; clock {F_CLK / 1e6:.0f} MHz")
    print("Định dạng context v0: 8 từ × 16 bit = 16 byte")
    tong_ab = 0
    for c in (A, B):
        in_context(c)
    _, _, va = vung(A)
    _, _, vb = vung(B)
    cuoi = max(d + n for _, d, n in va + vb)
    print(f"\nA và B cùng nằm trong bộ nhớ: dùng tới địa chỉ {cuoi - 1:#06x}"
          f" ({100 * cuoi / BO_NHO:.1f}% bộ nhớ). IN của B = OUT của A ({B['IN_BASE']:#06x}).")
    in_context(C)

    print("\n### Context lỗi (mỗi cái sai đúng một chỗ)")
    LOI[-1] = (LOI[-1][0], LOI[-1][1], ma_hoa(A)[7] & 0xFF)     # L11: giữ checksum của A gốc
    for ten, ctx, cs in LOI:
        tu = ma_hoa(ctx, sua_checksum=cs)
        ma, mo_ta = kiem(tu)
        print(f"  {ten:<28} → {ma}: {mo_ta}")

    print("\n### Bề rộng accumulator (trường hợp xấu nhất: mọi tích cùng dấu, cực đại)")
    for ten, n in (("A", 1 * 9), ("B", 4 * 9), ("C", 1 * 9), (f"IC = {KENH_MAX}, K = 3 (giới hạn phần cứng)", KENH_MAX * 9)):
        lo, hi = n * TICH_MIN, n * TICH_MAX
        print(f"  {ten:<36} {n:>3} tích → tổng trong [{lo}, {hi}] → cần {bit_co_dau(lo, hi)} bit có dấu")
    lo, hi = KENH_MAX * 9 * TICH_MIN, KENH_MAX * 9 * TICH_MAX
    b_lo, b_hi = -(1 << (BIAS_BIT - 1)), (1 << (BIAS_BIT - 1)) - 1
    print(f"  cộng bias {BIAS_BIT} bit có dấu: [{lo + b_lo}, {hi + b_hi}] → cần {bit_co_dau(lo + b_lo, hi + b_hi)} bit"
          " → chọn acc 24 bit")
    print("  acc 20 bit của project MNIST đủ vì chặn trên tính từ trọng số THẬT; datapath dùng chung phải tính"
          " theo trường hợp xấu nhất (B đã cần 21 bit)")

    print("\n### Ngân sách flip-flop chỉ để GIỮ context (864 FF trên chip)")
    print(f"  2 context để nguyên trong thanh ghi: 2 × 128 = 256 FF = {100 * 256 / 864:.0f}%")
    print("  context để trong BSRAM, chỉ giải mã context đang chạy vào thanh ghi: khoảng 80 FF (ước lượng)")
    print("\n### Đổi cấu hình bằng context so với tổng hợp lại")
    print(f"  đọc 16 byte context có sẵn trong BSRAM: 16 chu kỳ = {16 / F_CLK * 1e6:.2f} µs")
    print(f"  nạp 16 byte context qua UART: {16 * 10 / UART_BAUD * 1e3:.2f} ms")
    print("  tổng hợp + đặt-đi dây + đóng gói lại 1 thiết kế MAC nhỏ: đo được 4,2–4,5 giây (3 lần, máy ảo, chưa tính nạp board)")
