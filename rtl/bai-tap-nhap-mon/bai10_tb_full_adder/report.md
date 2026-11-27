# Bài 10 — Testbench tự kiểm tra cho Full Adder

**Công cụ:** Icarus Verilog 12 + `tools/ve_song.py`.

## 1. Đề bài

Viết testbench **tự kiểm tra** (self-checking) cho full adder của Bài 2: testbench tự so kết quả, tự in PASS/FAIL, người chạy không phải đọc sóng.

Các bài 1–9 đã tự kiểm từ đầu. Vì vậy bài 10 làm thêm câu hỏi ngược lại: **làm sao biết chính testbench là tốt?** Cách trả lời là đưa cho nó những mạch **cố tình sai** (đột biến, mutation) và xem nó có bắt được không.

| File | Nội dung |
|---|---|
| `full_adder.v` | bản sao nguyên vẹn mạch Bài 2 (mạch cần kiểm) |
| `fa_dot_bien.v` | 4 bản cố tình sai |
| `tb_full_adder_tu_kiem.v` | testbench |

## 2. Bốn đột biến

| Bản | Lỗi | Kiểu lỗi ngoài đời | Sai ở mấy tổ hợp / 8 |
|---|---|---|---|
| đột biến 1 | `cout = a & b` | quên một nhánh của biểu thức | 2 (011, 101) |
| đột biến 2 | `sum = a ^ b` | quên một đầu vào | 4 (mọi dòng cin = 1) |
| đột biến 3 | `cout = a \| b \| cin` | hiểu sai đề ("ít nhất 1" thay vì "ít nhất 2") | 3 (001, 010, 100) |
| đột biến 4 | không gán cout | sót dây, đầu ra thả nổi (z) | 8, nhưng **chỉ `!==` mới bắt được** |

## 3. Cấu trúc testbench — `tb_full_adder_tu_kiem.v`

```verilog
// cùng một bộ đầu vào cho 5 mạch: 1 đúng + 4 đột biến
full_adder   d0 (.a(a), .b(b), .cin(cin), .sum(sum[0]), .cout(cout[0]));
fa_dot_bien1 d1 (...);  ...  fa_dot_bien4 d4 (...);

task kiem_mot_ca(input A, B, CIN, input in_ra);
    a = A; b = B; cin = CIN;  #10;
    tong = A + B + CIN;                         // tham chiếu bằng số học
    for (j = 0; j < 5; j = j + 1)
        if ({cout[j], sum[j]} !== tong[1:0]) so_sai[j] = so_sai[j] + 1;
endtask
```

Các yếu tố của một testbench tự kiểm "đúng nghề":

| Yếu tố | Ở đây | Vì sao |
|---|---|---|
| Mô hình tham chiếu | `a + b + cin = 2·cout + sum`, phép cộng số nguyên | độc lập với cổng XOR/AND của mạch. So 2 bit trong một lần |
| `task` dùng chung | `kiem_mot_ca` | thêm phép thử chỉ cần 1 dòng, không chép code |
| Nhiều nguồn kích thích | vét cạn 8 + ngẫu nhiên 1.000 + giữ ổn định 100 ns | vét cạn để chứng minh, ngẫu nhiên tập dùng cho mạch lớn, giữ ổn định để bắt mạch "tự đổi" |
| Seed cố định | `seed = 2026` | chạy lại ra y hệt, lỗi tái hiện được |
| So bằng `!==` | | bắt cả x và z (đột biến 4) |
| Đếm lỗi, tổng kết | `so_sai[]` từng mạch | một dòng KẾT QUẢ cuối, đọc là biết |
| **Kiểm testbench** | 4 đột biến chạy cùng lúc | mạch đúng phải PASS, **mọi** đột biến phải bị bắt |

## 4. Kết quả

```
== 1. Vét cạn 8 tổ hợp (cột = {cout,sum} của từng mạch) ==
  0+0+0 = 0 | đúng: 00 | đb1: 00 đb2: 00 đb3: 00 đb4: z0
  0+0+1 = 1 | đúng: 01 | đb1: 01 đb2: 00 đb3: 11 đb4: z1
  0+1+0 = 1 | đúng: 01 | đb1: 01 đb2: 01 đb3: 11 đb4: z1
  0+1+1 = 2 | đúng: 10 | đb1: 00 đb2: 11 đb3: 10 đb4: z0
  1+0+0 = 1 | đúng: 01 | đb1: 01 đb2: 01 đb3: 11 đb4: z1
  1+0+1 = 2 | đúng: 10 | đb1: 00 đb2: 11 đb3: 10 đb4: z0
  1+1+0 = 2 | đúng: 10 | đb1: 10 đb2: 10 đb3: 10 đb4: z0
  1+1+1 = 3 | đúng: 11 | đb1: 11 đb2: 10 đb3: 11 đb4: z1
== 2. Ngẫu nhiên 1.000 lần (seed 2026) ==
== 3. Giữ ổn định: đầu vào đứng yên 100 ns, đầu ra không được đổi ==
== Tổng kết (1010 phép thử) ==
  mạch đúng   : sai 0 lần -> PASS
  đột biến 1 : sai 235 lần -> bị bắt (tốt)
  đột biến 2 : sai 515 lần -> bị bắt (tốt)
  đột biến 3 : sai 389 lần -> bị bắt (tốt)
  đột biến 4 : sai 1009 lần -> bị bắt (tốt)
KẾT QUẢ: PASS — mạch đúng qua hết, testbench bắt được 4/4 đột biến
```

Đối chiếu số lần sai với tỉ lệ lý thuyết ở mục 2:
- Đột biến 1 sai 2/8 = 25 %. Đo được 235/1.009 ≈ 23 %.
- Đột biến 2 sai 4/8 = 50 %. Đo được 515/1.009 ≈ 51 %.
- Đột biến 3 sai 3/8 = 37,5 %. Đo được 389/1.009 ≈ 39 %.
- Đột biến 4 sai mọi lần trên tổng 1.009 phép thử. Phép kiểm "giữ ổn định" chỉ so mạch đúng nên không tính.

Phần ngẫu nhiên phân bố đều, khớp với tỉ lệ tính tay.

**Mở rộng ra cả bộ bài** (`tools/kiem_dot_bien.py`): áp cùng ý tưởng cho Bài 2–9, mỗi bài 1–2 lỗi cố tình. Testbench bắt được **14/14**. Xem bảng ở README.

![Waveform bài 10](song.png)

**Đọc waveform** (chỉ phần vét cạn 0–80 ns): `sum[4:0]` và `cout[4:0]` là 5 bit của 5 mạch xếp cạnh nhau. `cout` có màu đỏ suốt (nhãn "x", vì công cụ vẽ gộp z vào x), do bit 4 của đột biến 4 là z. Đây chính là thứ `!==` bắt được còn `!=` thì bỏ qua. Ví dụ đoạn 10–20 ns (`001`): sum = 27 = `11011`₂, đọc từ bit 0 lên: mạch đúng = 1, đb1 = 1, đb2 = 0, đb3 = 1, đb4 = 1. Khớp bảng in ở trên.

## 5. Bài học rút ra

1. **Testbench cũng là code, cũng có thể sai.** Một testbench luôn in PASS là testbench nguy hiểm nhất. Đột biến là cách kiểm testbench rẻ và hiệu quả.
2. **`!==` khác `!=`.** `z != 1` cho kết quả x, mà `if (x)` thì không chạy nhánh nào, nên lỗi lọt. `z !== 1` cho kết quả 1, nên lỗi bị bắt. Testbench phải dùng `===` / `!==`.
3. **Tham chiếu ở mức cao hơn mạch** (phép cộng số học thay vì cổng logic) thì khó sai cùng kiểu với mạch.
4. **Ngẫu nhiên cần seed cố định** để khi FAIL còn chạy lại đúng trường hợp đó mà sửa.
5. **Liên hệ CNN:** khi RTL conv1 xong, testbench sẽ đọc ảnh và trọng số từ file, so 6.272 giá trị acc với `golden_int8/01_conv1_acc.txt` bằng đúng khuôn này: task so từng phần tử, đếm lỗi, dòng KẾT QUẢ cuối. Golden C đóng vai mô hình tham chiếu.

## 6. Câu hỏi tự kiểm

1. Nếu testbench chỉ có phần ngẫu nhiên 10 lần (không vét cạn), đột biến nào dễ lọt nhất?
2. Vì sao đột biến 4 cho ra `z` chứ không phải `x`?
3. Đổi `!==` thành `!=` trong task thì đột biến nào lọt?
4. Một đột biến mà testbench **không thể** bắt được dù vét cạn thì nói lên điều gì?

<details><summary>Đáp án</summary>

1. Đột biến 1: chỉ sai 2/8 tổ hợp. Xác suất 10 lần ngẫu nhiên đều né được 2 tổ hợp đó là (6/8)¹⁰ ≈ 5,6 %.
2. Không có gì lái dây cout, nên Verilog để giá trị là z (trở kháng cao, thả nổi). Còn x là khi có giá trị nhưng không xác định, ví dụ hai nguồn lái ngược nhau hoặc thanh ghi chưa reset.
3. Đột biến 4: `{z,s} != tong` cho kết quả x, nên không tăng `so_sai`. Ba đột biến kia vẫn bị bắt.
4. Đó là đột biến "tương đương": nó cho cùng đầu ra với mạch đúng ở mọi đầu vào, tức là thực chất không phải lỗi. Ví dụ viết `cout = a·b + a·cin + b·cin` thay cho `a·b + cin·(a⊕b)`.
</details>

## Chạy lại

```bash
./chay.sh bai10_tb_full_adder
python3 tools/kiem_dot_bien.py        # đột biến cho bài 2–9
```
