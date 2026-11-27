# Đề tài 5 — Chuẩn bị trao đổi với Thầy (T7 28/11/2026, 13h00, D302B)

**Đề tài:** Thiết kế và thử nghiệm bộ mô tả lớp CNN (context) trên FPGA · Chủ nhiệm: Nguyễn Trần Anh Khoa · GVHD: ThS. Huỳnh Hoàng Hà

> Đây là **bản nháp để trao đổi sơ bộ**, chưa phải thiết kế chốt. Số liệu tài nguyên lấy từ công cụ tổng hợp chạy thật,
> số liệu context lấy từ `tinh_kha_thi.py`. Chỗ nào là ước lượng thì có ghi "ước lượng".

---

## 0. Tóm tắt 1 phút (nói trước với Thầy)

1. **Đề tài làm gì:** một datapath tích chập dùng chung chạy được **nhiều cấu hình lớp**, nhờ nạp **bộ mô tả lớp (context)**
   lúc chạy thay vì tổng hợp lại. Thử 2 context hợp lệ và vài context lỗi trên **cùng bitstream**, so với mô hình tham chiếu.
2. **Vị trí trong lộ trình của Thầy:** đây chính là *giải pháp 3, "accelerator theo tập lệnh, controller giải mã lệnh trong
   context BRAM"* trong video Step3 (`docs/tong-hop-video-thay.md`), làm ở quy mô nhỏ.
3. **Ràng buộc lớn nhất, đo thật trên GW1NZ-1 (Tang Nano 1K):** chip **không có khối nhân cứng (DSP)**.
   - 1 bộ MAC int8 song song (acc 24 bit) tốn **393/1.152 LUT4 (34%)**.
   - 9 bộ nhân song song cần **3.625 LUT4 (314%)**, không vừa.
   - Bộ nhân dịch-cộng tuần tự (có dấu) chỉ tốn **174 LUT4 (15%)**, nhưng mỗi tích mất 8 chu kỳ.
   - acc phải **24 bit**: datapath dùng chung chạy context bất kỳ (IC tới 16), nên không dùng lại được 20 bit của MNIST.
4. **Không cần Vivado.** Tang Nano 1K tổng hợp được bằng Gowin EDA (bản Education có macOS từ 11/2024), hoặc bằng chuỗi
   mã nguồn mở Yosys + nextpnr + Apicula. Mình đã chạy chuỗi này cho GW1NZ-1: một thiết kế nhỏ mất khoảng 4,2–4,5 giây.
5. **Board 1K chỉ có USB-JTAG, không có USB-UART.** Muốn nạp context từ PC phải thêm mạch USB-UART rời. Giai đoạn đầu
   có thể nạp sẵn context vào BSRAM.
6. **Đề xuất:** làm Hướng A trước (thanh ghi cấu hình + 1 MAC + 2 context A→B chạy nối tiếp). Hướng B (chuỗi context tự chạy,
   nạp ngầm context kế) là phần mở rộng có giá trị nghiên cứu. Chạy conv1 thật của SmallCNN để sau, hoặc làm trên kit lớn hơn.

---

## 1. Thuyết minh yêu cầu gì

| Mục | Nội dung (tóm từ thuyết minh) |
|---|---|
| Mục tiêu | (1) tìm hiểu thông số mô tả một lớp CNN và cách lưu, nạp context; (2) thiết kế cấu trúc context, khối giải mã, điều khiển datapath tích chập nhỏ, kiểm bằng mô phỏng; (3) thử trên kit FPGA với **hai context, cùng datapath, cùng bitstream**, đối chiếu mô hình tham chiếu |
| Trường context | kích thước tensor, kernel, stride, **padding** (Nội dung 1), địa chỉ vùng dữ liệu |
| Kiểm thử | hai context hợp lệ, **một số context lỗi**, trạng thái sau reset, số chu kỳ, khả năng chuyển cấu hình giữa các lần chạy |
| Giới hạn tự đặt | context đơn giản *không* được coi là phát minh mới; **không** chuyển context giữa lúc đang tính |
| Sản phẩm | chương trình máy tính (tạo context, dữ liệu, mô hình tham chiếu), mô hình thực nghiệm trên kit FPGA, báo cáo tổng kết |

---

## 2. Mạch chung (bản nháp)

![Sơ đồ khối đề tài 5](so-do-khoi.png)

| Khối | Việc | Liên quan |
|---|---|---|
| Cổng nạp UART | nhận context, dữ liệu từ PC; gửi kết quả, trạng thái về | dùng lại UART của **đề tài 1** (Vinh) nếu được |
| Bộ giải lệnh host | 4 lệnh: `GHI_CTX(khe)`, `GHI_MEM(địa chỉ)`, `CHAY(khe)`, `DOC(địa chỉ)` | |
| Bộ nhớ context | 2 khe A, B, mỗi khe 16 byte | để trong BSRAM/SSRAM (xem mục 3.4), liên quan **đề tài 3** |
| Kiểm + giải mã context | kiểm 8 loại lỗi (E1–E8), tính kích thước ra | trọng tâm đề tài 5 |
| Thanh ghi cấu hình đang chạy | chốt context lúc `CHAY`, giữ nguyên tới khi xong | "không đổi context giữa lúc tính" |
| FSM điều khiển | RỖI → NẠP → KIỂM → CHẠY → XONG / LỖI | cấu trúc 3 khối như Bài 9 |
| Khối sinh địa chỉ (AGU) | 6 bộ đếm lồng nhau, sinh địa chỉ IN/W/B/OUT, phát hiện ô đệm | bộ đếm như Bài 7 |
| Datapath | 1 MAC int8 → acc 24 bit (mục 3.3), bias, requantize (dịch + kẹp), ReLU | **đề tài 4, 6, 7** |
| BSRAM 8 KB | vùng IN, W, B, OUT đặt theo địa chỉ trong context | **đề tài 3** |
| Bộ đếm chu kỳ | đo số chu kỳ mỗi lần chạy, báo mã lỗi | số liệu cho Nội dung 4 |

### 2.1 Một lần chạy context

```
RỖI ──CHAY(khe)──► NẠP: đọc 16 byte context của khe vào bộ kiểm
                    │
                    ▼
                  KIỂM: E1 … E8 ──lỗi──► LỖI (giữ mã lỗi, KHÔNG đụng bộ nhớ) ──► RỖI
                    │ hợp lệ
                    ▼
                  CHẠY: for oc, oy, ox:              ← mỗi điểm ra
                           acc = bias[oc]
                           for ic, ky, kx: acc += in · w   (ô đệm → đưa 0 vào MAC)
                           out = kẹp((acc + c) >> SHIFT), ReLU nếu bật, ghi OUT
                    │
                    ▼
                  XONG: chốt số chu kỳ ──► RỖI
```

Công thức địa chỉ giống hệt golden C của project MNIST:

```
in  = IN_BASE  + (ic·H + iy)·W + ix        với iy = oy·S + ky − P,  ix = ox·S + kx − P
w   = W_BASE   + ((oc·IC + ic)·K + ky)·K + kx
out = OUT_BASE + (oc·Ho + oy)·Wo + ox
```

GW1NZ-1 không có bộ nhân cứng nên AGU **cộng dồn bước nhảy** thay vì nhân. Ví dụ kx tăng 1 thì `in += 1`, hết hàng kernel
thì `in += W − K`, và tương tự cho các vòng ngoài. Ô đệm (iy hoặc ix nằm ngoài ảnh) đưa số 0 vào MAC, giữ quy ước
"đệm 0, luôn đủ K·K tap" của project.

### 2.2 Định dạng context v0: 8 từ × 16 bit = 16 byte

| Từ | Bit | Trường | Ghi chú |
|---|---|---|---|
| 0 | [15:12] | MAGIC = `0xC` | sai thì báo E1 |
| | [11:10] | VER = 0 | |
| | [9:8] | OP | 0 = conv; 1–3 dự trữ (sau này: pool, fc) |
| | [7:6] | mã K | 0 → 1×1, 1 → 3×3; 2, 3 dự trữ |
| | [5:4] | mã S | 0 → 1, 1 → 2 (chia bằng dịch bit); 2, 3 dự trữ |
| | [3] | P | padding 0 hoặc 1 |
| | [2] | RELU | bật ReLU |
| | [1] | LAST | context cuối của chuỗi (dùng ở hướng B) |
| | [0] | dự trữ | ghi 0 |
| 1 | [15:8] / [7:0] | IC / OC | 1…16 |
| 2 | [15:8] / [7:0] | H / W | 1…32 |
| 3 – 6 | 16 bit mỗi từ | IN_BASE, W_BASE, B_BASE, OUT_BASE | địa chỉ byte, bộ nhớ 8 KB |
| 7 | [15:11] | SHIFT | requantize: `kẹp((acc + c) >> SHIFT, −128, 127)`, c = 2^(SHIFT−1); riêng SHIFT = 0 thì c = 0 |
| | [10:8] | dự trữ | ghi 0 |
| | [7:0] | CHECKSUM | XOR **15 byte**: 14 byte của từ 0–6 và byte cao của từ 7 (có SHIFT), bắt context hỏng khi nạp |

Kích thước ra tính trong phần cứng: `Ho = ((H + 2P − K) >> log2 S) + 1`. S chỉ là 1 hoặc 2 nên không cần bộ chia.

Bias lưu 4 byte (int32) nhưng phải nằm trong **23 bit có dấu** để acc 24 bit không tràn (mục 3.3). Chương trình sinh dữ liệu
trên PC kiểm điều này. Context không chứa dữ liệu, nên bộ kiểm context không kiểm được bias.

### 2.3 Hai context thử nghiệm: A rồi B, B đọc thẳng đầu ra của A

| | Context A (lớp 1) | Context B (lớp 2) | Context C, tuỳ chọn (conv1 SmallCNN) |
|---|---|---|---|
| IC → OC | 1 → 4 | 4 → 4 | 1 → 8 |
| H × W, K, S, P | 8×8, 3, **1**, 1 | 8×8, 3, **2**, 1 | 28×28, 3, 1, 1 |
| Đầu ra | 4×8×8 = 256 điểm | 4×4×4 = 64 điểm | 8×28×28 = 6.272 điểm |
| Vùng nhớ | IN 0x0000 · W 0x0040 · B 0x0070 · OUT 0x0100 | **IN 0x0100 (= OUT của A)** · W 0x0200 · B 0x02A0 · OUT 0x0300 | bản đồ nhớ riêng |
| Byte dùng | 372 (4,5%) | 480 (5,9%) | 7.160 (**87,4%**) |
| MAC | 2.304 | 2.304 | 56.448 |
| Chu kỳ, 1 MAC song song (ước lượng) | 3.840 ≈ 142 µs | 2.688 ≈ 100 µs | 94.080 ≈ 3,5 ms |
| Chu kỳ, MAC dịch-cộng (ước lượng) | 22.272 ≈ 825 µs | 21.120 ≈ 782 µs | 545.664 ≈ 20,2 ms |
| SHIFT | 7 (giá trị thử) | 8 (giá trị thử) | 0, chỉ giữ chỗ |
| Mã hoá 8 từ (hex) | `C04C 0104 0808 0000 0040 0070 0100 3880` | `C05E 0404 0808 0100 0200 02A0 0300 407C` | `C04E 0108 1C1C 0000 0310 0360 0380 0074` |

- A và B **khác nhau ở IC, stride, kích thước ra và địa chỉ** nhưng chạy trên cùng một datapath. Chỉ có context thay đổi.
- B đọc vùng OUT của A làm IN, nên thử luôn được việc **nối 2 lớp** mà PC không cần chép dữ liệu qua lại. A và B cùng nằm
  trong bộ nhớ, dùng 10,2% BSRAM.
- C là conv1 thật của SmallCNN (cùng 56.448 MAC như golden C). C vừa bộ nhớ nếu chạy riêng, nhưng **không vừa** nếu đặt
  chung với A/B (xem context lỗi L6).
- SHIFT của A, B chọn lại khi sinh dữ liệu thử. C chỉ dùng để tính bộ nhớ và chu kỳ. Requantize chỉ dịch không khớp được
  golden int8 (golden dùng M0), nên SHIFT của C để 0.

### 2.4 Context lỗi: mỗi cái sai đúng một chỗ, testbench phải ra đúng mã

| Context lỗi | Mã | Ý nghĩa |
|---|---|---|
| L8 MAGIC sai | E1 | không phải context / sai phiên bản |
| L5 checksum sai, L11 SHIFT lật 1 bit khi nạp | E2 | context hỏng khi nạp qua UART |
| L9 OP = 1 | E3 | loại lớp chưa hỗ trợ |
| L1 K = 5, L2 S = 3 | E4 | mã trường nằm trong vùng dự trữ |
| L3 H = 0, L7 IC = 17 | E5 | bằng 0 hoặc vượt giới hạn phần cứng |
| L10 H = 2, P = 0 (H < K) | E6 | kích thước ra ≤ 0 |
| L6 C đặt chung bản đồ A/B | E7 | vùng OUT vượt 8 KB (0x0800 + 6.272 > 8.192) |
| L4 OUT chồng lên IN | E8 | ghi đè dữ liệu đang đọc |

11 context lỗi, đủ cả 8 mã. `tinh_kha_thi.py` chạy cả 11 và ra đúng mã.
Mục tiêu kiểm thử: **100% context lỗi bị bắt, và khi lỗi thì bộ nhớ không bị ghi** (kiểm bằng cách đọc lại toàn bộ BSRAM).

---

## 3. Ràng buộc phần cứng của Tang Nano 1K

### 3.1 Tài nguyên chip

| Tài nguyên | GW1NZ-1 (Tang Nano 1K) | Ghi chú |
|---|---|---|
| LUT4 | 1.152 | |
| Flip-flop | 864 | |
| BSRAM | 72 Kbit = 4 khối 18 Kbit | dùng kiểu 2K × 9 bit, lưu byte được 4 × 2.048 = **8.192 byte** |
| Bộ nhân 18×18 (DSP) | **không có** | bảng của Gowin không có dòng này cho GW1NZ-1; công cụ đặt-đi dây báo không có chỗ cho ô MULT9X9 |
| Clock | thạch anh 27 MHz | |
| Debugger | USB-JTAG | **không có USB-UART** (Tang Nano 9K mới có) |

### 3.2 Đo tài nguyên 3 phương án MAC (Yosys 0.71 + nextpnr-himbaechel 0.11.1 + Apicula 0.32, `synth_gowin -nodsp`)

Cả 3 phương án: int8 có dấu, acc 24 bit.

| Phương án | LUT4 | Flip-flop | ALU | Fmax sau đi dây | Kết luận |
|---|---|---|---|---|---|
| 1 bộ nhân 8×8 song song | **393 (34%)** | 40 | 44 | 56,29 MHz | vừa, chạy được ở 27 MHz |
| Nhân dịch-cộng tuần tự (8 chu kỳ/tích) | **174 (15%)** | 85 | 86 | 121,82 MHz | rẻ, chậm hơn khoảng 6–9 lần |
| 9 bộ nhân song song (1 điểm conv 3×3/chu kỳ) | **3.625 (314%)** | 112 | 210 | — | **không vừa chip** |

- Số đo có tính cả mạch LFSR nhỏ dùng để sinh dữ liệu thử. Chạy lại bằng `uoc-luong-tai-nguyen/do_tai_nguyen.sh`.
- Bộ nhân dịch-cộng xử lý số có dấu như sau: mở rộng dấu số bị nhân; tích riêng của bit dấu số nhân thì **trừ** chứ
  không cộng (bù 2).
- `tb_mac_tuan_tu.v` kiểm cả bộ dịch-cộng lẫn MAC song song trên đủ 65.536 cặp int8: khớp hết. Thử cài lỗi:
  - bỏ phép trừ → testbench báo sai 32.640 cặp;
  - bỏ mở rộng dấu → testbench cũng báo sai 32.640 cặp.

**Hệ quả:**
- Quy ước "9 bộ nhân song song, 1 chu kỳ/điểm" của project MNIST (tính cho FPGA có DSP) **không áp dụng được** trên kit 1K.
  Đề tài 5 nên dùng **1 MAC**. Đây cũng là chỗ nối với đề tài 6 (tuần tự hay song song).
- **Ngân sách LUT sơ bộ (ước lượng):** MAC 393 + AGU, FSM, bộ kiểm context khoảng 200–300 + UART khoảng 100, tổng
  700–800/1.152. Vừa nhưng sát. Phương án dịch-cộng còn dư nhiều chỗ hơn.
- **Requantize:** project MNIST requantize bằng `acc × M0` (M0 31 bit). Với acc 24 bit, đó là phép nhân 24 × 31 bit.
  Trên chip không có DSP thì phép nhân này quá đắt. Đề xuất cho đề tài 5: requantize **chỉ dịch + kẹp** (trường SHIFT).
  Mô hình tham chiếu dùng đúng quy tắc đó nên vẫn so được từng bit. Muốn chạy conv1 SmallCNN khớp golden int8 thì cần bộ
  nhân, tức cần kit lớn hơn. Tang Nano 9K có 20 bộ nhân 18×18, BSRAM 468 Kbit và có USB-UART.

### 3.3 Bề rộng accumulator: 24 bit, không phải 20

Tích int8 × int8 nằm trong [−16.256, 16.384]. Trường hợp xấu nhất là mọi tích cùng dấu và đạt cực đại.

| Trường hợp | Số tích mỗi điểm ra | Tổng xấu nhất | Cần |
|---|---|---|---|
| A, C (IC = 1) | 9 | [−146.304, 147.456] | 19 bit có dấu |
| B (IC = 4) | 36 | [−585.216, 589.824] | **21 bit** → acc 20 bit đã tràn |
| Giới hạn phần cứng (IC = 16, K = 3) | 144 | [−2.340.864, 2.359.296] | 23 bit |
| Thêm bias 23 bit có dấu | 144 | [−6.535.168, 6.553.599] | **24 bit** |

- Project MNIST dùng acc 20 bit là đúng. Ở đó chặn trên được tính từ trọng số thật của SmallCNN.
- Datapath dùng chung phải chạy được context bất kỳ, nên phải tính theo trường hợp xấu nhất.
- Chọn **acc 24 bit**. So với bản 20 bit đo trước đó, chỉ tốn thêm 5 LUT4 và 4 FF (388 → 393 LUT4).
- Bảng này do `tinh_kha_thi.py` tính.

### 3.4 Context để ở đâu

| Cách | Chi phí | Nhận xét |
|---|---|---|
| 2 context để nguyên trong thanh ghi | 2 × 128 = 256 FF = **30%** số flip-flop | nhanh nhất nhưng tốn |
| Context trong BSRAM/SSRAM, chỉ chốt context đang chạy | khoảng 80 FF (ước lượng) + 16 chu kỳ đọc | **đề xuất**; liên quan đề tài 3 (thanh ghi, LUTRAM, BSRAM) |

### 3.5 Đổi cấu hình bằng context so với tổng hợp lại

| Cách đổi cấu hình lớp | Thời gian |
|---|---|
| Đọc 16 byte context có sẵn trong BSRAM | 16 chu kỳ = 0,59 µs |
| Nạp 16 byte context qua UART 115.200 baud | 1,39 ms |
| Tổng hợp + đặt-đi dây + đóng gói lại một thiết kế MAC nhỏ | 4,2–4,5 giây (đo 3 lần trên máy ảo, chưa tính nạp board) |

Lý do chính để dùng context **không phải** vì tổng hợp lại lâu (với thiết kế nhỏ chỉ vài giây). Lý do là trong **một lần
suy luận**, mạng nhiều lớp phải đổi cấu hình liên tục giữa các lớp. Không thể nạp lại bitstream giữa hai lớp. Context
cho phép đổi lớp trong vài chu kỳ, trên cùng một mạch đã kiểm thử.

### 3.6 Công cụ: không cần Vivado

| Chuỗi công cụ | Chạy trên Mac M2 | Ghi chú |
|---|---|---|
| Gowin EDA bản Education | có (bản macOS từ V1.9.10.03, 11/2024) | Sipeed liệt kê Tang Nano 1K trong danh sách chip bản Education hỗ trợ |
| Mã nguồn mở: Yosys + nextpnr-himbaechel + Apicula | có: `pip install yowasp-yosys yowasp-nextpnr-himbaechel-gowin apycula` | Apicula hỗ trợ Tang Nano 1K (GW1NZ-LV1QN48C6/I5); đã dùng để đo mục 3.2 |
| Nạp board: openFPGALoader | có (`brew install openfpgaloader`) | tên board `tangnano1k` |

---

## 4. Các hướng đi (để Thầy chọn)

| Hướng | Làm gì | Ưu | Nhược / rủi ro |
|---|---|---|---|
| **A. Thanh ghi cấu hình** (giống "hardware layer" của NVDLA) | host ghi context → `CHAY` → xong → host ghi context kế. 1 MAC. Hai context A, B | đúng thuyết minh, ít rủi ro, vừa chip 1K | đổi lớp phải chờ host, PC tham gia mỗi lớp |
| **B. Chuỗi context + nạp ngầm** | các context xếp liên tiếp trong BSRAM, cờ LAST báo hết chuỗi. FSM tự chạy A → B. Thêm thanh ghi "bóng": nạp context kế trong lúc lớp trước đang chạy (như 2 nhóm thanh ghi ping-pong của NVDLA) | đổi lớp gần như **0 chu kỳ chờ**, có số liệu để báo cáo; mở đường lên mini-ISA | thêm khoảng 100 FF cho thanh ghi bóng (ước lượng), FSM phức tạp hơn |
| **C. Gắn project MNIST** | chạy conv1 → conv3 của SmallCNN bằng context, so golden int8 | kết quả "thật", dùng lại toàn bộ golden C | 1K thiếu bộ nhân (requant M0) và thiếu bộ nhớ (conv1 đã dùng 87,4%) → cần kit lớn hơn hoặc chia tile |
| **D. Tích hợp nhóm** | context điều khiển PE array (ĐT4), toán tử ReLU/MaxPool/requant (ĐT7), giao tiếp ready/valid (ĐT8), UART (ĐT1) | giống hệ thống thật, 9 đề tài ghép thành một accelerator | phụ thuộc tiến độ người khác; chỉ nên **thống nhất giao diện** (start/done, ready/valid, độ rộng dữ liệu) |

**Khuyến nghị:** A trước (khoảng 4 tuần), rồi lên B. C làm khi đổi kit hoặc ở giai đoạn sau. D chỉ chốt giao diện.

### Câu hỏi nghiên cứu đề xuất: đo được, có số

1. **Chi phí của tính linh hoạt.** So cùng datapath ở hai bản: **tham số cố định** (`parameter`, đổi là phải tổng hợp lại,
   nối với **đề tài 2** của bạn Tùng) và **context**. Báo chênh lệch LUT, FF, Fmax. Trong các bài mình đã tra, phần lớn
   chạy trên FPGA lớn có DSP và hiếm khi tách riêng chi phí của phần điều khiển. Trên chip 1K không DSP thì con số này
   lại rất rõ.
2. **Thời gian đổi lớp:** hướng A (chờ host) so với hướng B (nạp ngầm), tính bằng số chu kỳ.
3. **Độ phủ kiểm lỗi:** 8 mã lỗi (11 context lỗi), tỉ lệ bị bắt, và bộ nhớ có còn nguyên sau khi báo lỗi không.

---

## 5. Thế giới đang làm gì

**Cách phân loại để định vị đề tài:**
- Khảo sát của Venieris và cộng sự (ACM CSUR 2018) chia accelerator CNN trên FPGA thành 2 kiểu:
  - **streaming**: mỗi lớp một khối phần cứng riêng;
  - **một khối tính dùng chung**: các lớp được ánh xạ thành **chuỗi lệnh**, chạy trên cùng kiến trúc mà không cần tổng
    hợp lại.
- Khảo sát của Guo và cộng sự gọi kiểu thứ hai là "software design automation": **giữ nguyên accelerator, chỉ sinh lệnh khác**.
- **Đề tài 5 thuộc kiểu thứ hai, ở mức đơn giản nhất: mỗi lớp là một bộ mô tả.**

| Nhóm | Công trình | Ý chính liên quan đề tài 5 | Đọc miễn phí |
|---|---|---|---|
| Cấu hình theo lớp | **NVDLA** (NVIDIA, tài liệu mở) | mỗi "hardware layer" là một bộ thanh ghi cấu hình kèm lệnh kích hoạt, xong thì ngắt; đa số khối có 2 nhóm thanh ghi để CPU nạp lớp sau trong lúc lớp trước chạy | có |
| | **Eyeriss** (IEEE JSSC 2017) | cấu hình lại kiến trúc theo **hình dạng từng lớp** | có (bản tác giả) |
| | Choudhury và cs. (ACM TACO 2022)* | overlay CNN, host điều khiển bằng **control words**, cấu hình nằm trong control memory | kiểm trên ACM DL |
| Tập lệnh / overlay | **Angel-Eye** (IEEE TCAD 2018) | trình biên dịch chuyển CNN thành chuỗi lệnh; cùng phần cứng chạy nhiều CNN mà không cấu hình lại FPGA | có (bản tác giả) |
| | **OPU** (IEEE TVLSI 2020) | lệnh đặt trực tiếp các **thanh ghi tham số** điều khiển vi kiến trúc, rất gần với "context" | có (luận án UCLA) |
| | Deng và cs. (Sensors 2024)* | bộ xử lý 1-D CNN điều khiển bằng lệnh; FP16, CMOS | có (MDPI) |
| | VTA (IEEE Micro 2019) | kiến trúc tham số hoá + ISA 2 mức + JIT compiler | có (arXiv) |
| | Gemmini (DAC 2021) | bộ sinh accelerator, điều khiển bằng lệnh cấu hình từ CPU RISC-V | có (arXiv) |
| | RV-SCNN (IEEE TCAD 2025)* | lệnh mở rộng RISC-V cho CNN/SNN | **không** → pidantuan |
| | "Instruction Driven Cross-layer CNN Accelerator" (ACM TRETS 2018) | lệnh lập lịch xuyên lớp, bớt truyền dữ liệu trung gian | **không rõ** → pidantuan |
| | Shao và cs. (IET CDT 2024) | vi lệnh VLIW cấu hình accelerator cho nhiều loại lớp | có (Wiley OA) |
| Phản biện | Cambricon (ISCA 2016; ACM TOCS 2019) | lập luận rằng lệnh "cỡ lớp" kém linh hoạt hơn ISA mịn → cần nói rõ giới hạn này trong báo cáo | ISCA: không; TOCS: kiểm |
| Khảo sát | Venieris và cs. (ACM CSUR 2018); Guo và cs. (arXiv 1712.08934) | phân loại kiến trúc, dùng để viết phần tổng quan | có |
| Bối cảnh Việt Nam | MINA (IEEE TCAS-I 2025)*, đồng tác giả UIT – ĐHQG HCM | mảng PE linh hoạt + bộ phân phối bộ đệm cho 1-D CNN | **không** → pidantuan |
| | Phạm Văn Khoa và cs. (JTE 2023, HCMUTE)* | SoC dùng bus Wishbone trên FPGA | có |

\* = đã có trong thuyết minh. Mình đã tra lại cả 6 tài liệu của thuyết minh: đều tồn tại, tên và DOI khớp. Riêng MINA,
tác giả đầu thuộc NAIST (Nhật), đồng tác giả Trần Thị Điểm thuộc UIT – ĐHQG HCM, nên câu "có tác giả thuộc UIT" là đúng.
Danh sách đầy đủ DOI và link: `tai-lieu-tham-khao.md`.

**Nhận xét để nói với Thầy (mới dựa trên các bài đã tra, chưa phải khảo sát đầy đủ):**
- Các công trình trong bảng đều chạy trên FPGA hoặc ASIC có DSP và bộ nhớ lớn (Zynq, Kintex, VC709, CMOS 55 nm…). Trong
  số đó không bài nào nhắm tới chip cỡ 1K LUT, không DSP.
- Chi phí riêng của phần điều khiển (context, giải mã, kiểm lỗi) ít khi được tách ra để báo cáo.
- → Đề tài 5 làm đúng một việc nhỏ, đo được và có số: **"tính linh hoạt tốn bao nhiêu trên một chip rất nhỏ"**. Thuyết minh
  cũng đã tự đặt giới hạn là không coi context là phát minh mới.

---

## 6. Kết hợp pidantuan.com

- Thầy đã dặn: **"Tăng point thôi, chưa tải nhé"**, nên mình **chưa gửi yêu cầu tải bài nào**.
- Phần lớn bài ở mục 5 có bản đọc miễn phí (arXiv, trang tác giả, MDPI, NSF PAR), không tốn point.
- Khi Thầy cho tải, ưu tiên xin 3 bài khoá:
  1. MINA, `10.1109/TCSI.2025.3553837`
  2. RV-SCNN, `10.1109/TCAD.2024.3472293`
  3. Instruction Driven Cross-layer, `10.1145/3283452`
- Quy trình theo video 9 của Thầy: IEEE Xplore → lọc Journal → lấy DOI → đăng yêu cầu trên pidantuan.

---

## 7. Câu hỏi cho Thầy (xếp theo mức ưu tiên)

1. **Kit** có chắc là Tang Nano 1K (GW1NZ-1) không? Dự toán kit 1,5 triệu: có thể dùng Tang Nano 9K không? Kit 9K có bộ
   nhân cứng và USB-UART, chạy được hướng C.
2. **Datapath:** 1 MAC song song (393 LUT4) hay nhân dịch-cộng (174 LUT4)? Requantize chỉ dịch bit có được không, hay
   phải giữ M0 như project MNIST?
3. **Nạp context:** qua UART (cần mạch USB-UART rời) hay nạp sẵn trong BSRAM? Có dùng chung UART với đề tài 1 không?
4. **Phạm vi context:** chỉ conv, hay mô tả cả ReLU/MaxPool (đề tài 7)?
5. **Hướng nhấn mạnh:** "chi phí của tính linh hoạt" (bản tham số cố định so với bản context) có được không? Có làm chung
   phép so sánh với đề tài 2 không?
6. **Công cụ:** dùng Gowin EDA hay chuỗi mã nguồn mở? Báo cáo có bắt buộc số liệu từ Gowin EDA không?
7. **Lịch:** thuyết minh ghi 12 tháng (01–12/2027), còn Thầy nói 1–2 tháng là xong. Mốc thật là gì? Làm ngay hay chờ duyệt?
8. **Thành viên:** thuyết minh giao Nội dung 2 cho Minh, Nội dung 4 cho Vinh. Thực tế chia việc thế nào?
9. *(Nhắc lại)* Khoa quy định mỗi GVHD tối đa 4 đề tài, Thầy đang đứng 9. Hồ sơ giấy nộp Khoa **trước 01/12**: ai nộp,
   ký lúc nào?

---

## 8. Kế hoạch đề xuất nếu Thầy đồng ý hướng A → B (ước lượng)

| Tuần | Việc | Nội dung thuyết minh |
|---|---|---|
| 1 | Chốt định dạng context v0. Viết mô hình tham chiếu Python (conv theo context, sinh dữ liệu, xuất kết quả mong đợi). Đọc NVDLA, Angel-Eye, OPU, Venieris | ND1, ND3 |
| 2 | RTL bộ kiểm context + AGU. Testbench so chuỗi địa chỉ với Python, chạy 11 context lỗi | ND2, ND3 |
| 3 | MAC + requantize + FSM. Chạy A rồi B trong mô phỏng, khớp từng bit | ND3 |
| 4 | Tổng hợp cho GW1NZ-1, đo LUT/FF/Fmax. Nạp board khi có kit, LED báo PASS/FAIL | ND4 |
| 5–6 | UART + chuỗi context (hướng B), đo chu kỳ đổi lớp, so bản tham số cố định. Viết báo cáo | ND4, ND5 |

---

## 9. Liên hệ với project MNIST

- **Công thức địa chỉ, quy tắc làm tròn `floor(x + 0,5)`, dịch số học, kẹp:** đã chốt ở golden C int8, dùng lại nguyên.
- **10 bài RTL vừa làm** là các khối của mạch chung: Bài 5 (thanh ghi enable) cho thanh ghi cấu hình, Bài 7 (bộ đếm) cho
  AGU, Bài 9 (FSM 3 khối) cho bộ điều khiển, Bài 10 (testbench tự kiểm + đột biến) cho cách kiểm.
- **Nếu Thầy chọn hướng C,** đề tài 5 chính là phần RTL của project MNIST theo giải pháp 3 của Step3.

---

## Phụ lục: chạy lại

```bash
cd ~/mnist-digit-project/nckh/de-tai-05-context
python3 tinh_kha_thi.py                      # bảng mục 2.3, 2.4, 3.3, 3.4, 3.5
./uoc-luong-tai-nguyen/do_tai_nguyen.sh      # bảng mục 3.2 (cần: pip install yowasp-yosys yowasp-nextpnr-himbaechel-gowin apycula)
(cd uoc-luong-tai-nguyen && iverilog -g2012 -s tb_mac_tuan_tu -o /tmp/tb_mac tb_mac_tuan_tu.v mac_tuan_tu.v mac1.v \
  && vvp -n /tmp/tb_mac)                     # kiểm 2 bộ MAC trên 65.536 cặp int8 (cần iverilog)
dot -Tpng -Gdpi=130 so-do-khoi.dot -o so-do-khoi.png   # vẽ lại sơ đồ (cần: brew install graphviz)
```

## Nguồn tra cứu

- Tang Nano 1K (Sipeed): https://wiki.sipeed.com/hardware/en/tang/Tang-Nano-1K/Nano-1k.html
- So sánh Tang Nano 1K/4K/9K, debugger: https://en.wiki.sipeed.com/hardware/en/tang/Tang-Nano-9K/Nano-9K.html
- Bảng GW1NZ (Gowin): https://www.gowinsemi.com/en/product/littlebee_fpga/
- Gowin EDA Education có macOS: https://www.gowinsemi.com/en/about/detail/latest_news/91/
- Cài IDE, chip bản Education hỗ trợ: https://wiki.sipeed.com/hardware/en/tang/common-doc/install-the-ide
- Apicula: https://github.com/yosysHQ/apicula · openFPGALoader (Gowin): https://trabucayre.github.io/openFPGALoader/vendors/gowin.html
- NVDLA Hardware Architectural Specification: https://nvdla.org/hw/v1/hwarch.html
- Venieris và cs., khảo sát toolflow: https://arxiv.org/abs/1803.05900
