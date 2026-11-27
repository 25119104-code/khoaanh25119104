# Bài 8 — Thanh ghi dịch SIPO 8 bit

**Công cụ:** Icarus Verilog 12 + Yosys 0.33 + `tools/ve_song.py`.

## 1. Đề bài và tín hiệu

SIPO (Serial In, Parallel Out) nhận dữ liệu **nối tiếp** trên 1 dây, mỗi chu kỳ 1 bit, rồi gom lại thành byte ra **song song** 8 bit.

- Mỗi cạnh lên có `en = 1`: dịch q sang trái 1 bit, bit mới `sin` vào `q[0]`.
- Byte gửi theo thứ tự **bit cao trước** (MSB first): sau 8 lần dịch, bit gửi đầu tiên nằm ở `q[7]`, nên q đúng bằng byte đã gửi.
- `valid = 1` đúng 1 chu kỳ, ngay sau lần dịch thứ 8.

| Tín hiệu | Hướng | Độ rộng | Ý nghĩa |
|---|---|---|---|
| clk, rst | vào | 1 | clock, reset đồng bộ |
| en | vào | 1 | có bit mới trên sin |
| sin | vào | 1 | bit nối tiếp |
| q | ra | 8 | 8 bit gần nhất |
| valid | ra | 1 | vừa đủ 1 byte |

## 2. Ví dụ dịch byte A5 = 1010_0101

| Sau lần dịch | sin | q |
|---|---|---|
| 1 | 1 | 0000_000**1** |
| 2 | 0 | 0000_00**10** |
| 3 | 1 | 0000_0**101** |
| 4 | 0 | 0000_**1010** |
| 5 | 0 | 000**1_0100** |
| 6 | 1 | 00**10_1001** |
| 7 | 0 | 0**101_0010** |
| 8 | 1 | **1010_0101** = A5, valid = 1 |

## 3. RTL — `sipo8.v`

```verilog
always @(posedge clk) begin
    if (rst) begin q <= 0; dem <= 0; valid <= 0; end
    else begin
        valid <= 1'b0;
        if (en) begin
            q   <= {q[6:0], sin};          // dịch trái, sin vào bit 0
            dem <= dem + 3'd1;             // 3 bit: 7 + 1 = 0 tự quay vòng
            if (dem == 3'd7) valid <= 1'b1;
        end
    end
end
```

- **Phép dịch chỉ là nối dây:** `{q[6:0], sin}` không tốn cổng logic nào. Bit i của flip-flop sau nối vào bit i−1 của flip-flop trước. Phần cứng là 8 flip-flop xếp thành chuỗi.
- **Vì sao phải dùng `<=`:** viết tách từng bit `q[1] <= q[0]; q[2] <= q[1]; …` thì mọi phép gán cùng đọc giá trị **cũ** rồi cập nhật đồng thời, đúng là thanh ghi dịch. Nếu dùng `=` theo thứ tự đó, `q[1]` nhận `q[0]` mới, rồi `q[2]` lại nhận `q[1]` vừa mới gán. Kết quả là **một bit chạy suốt cả chuỗi trong một cạnh**, mô phỏng khác hẳn phần cứng.
- **Bộ đếm 3 bit** đếm số bit đã nhận, tự quay vòng sau 8 bit. `valid` là thanh ghi (`<=`) nên lên ở chu kỳ ngay sau lần dịch thứ 8, cùng lúc với q đã đủ byte.

Yosys: 12 flip-flop (8 cho q, 3 cho dem, 1 cho valid), 0 latch.

## 4. Kiểm thử

Testbench đóng vai **bên gửi**: tách byte thành 8 bit, gửi bit cao trước. Đáp án chính là byte đã gửi, không cần mô hình dịch bit.

| Kiểu | Chi tiết |
|---|---|
| Byte mẫu gửi liền | A5, 3C, FF, 00 |
| Có khoảng nghỉ | byte 96, chèn 3 chu kỳ `en = 0` giữa bit 4 và bit 3. Lúc nghỉ, sin là bit rác, thanh ghi phải đứng yên |
| Ngẫu nhiên | 50 byte ngẫu nhiên, nghỉ 0–3 chu kỳ ngẫu nhiên trước mỗi bit |
| Bộ kiểm chạy song song | một khối `always` riêng: mỗi lần valid = 1 thì so q với byte kế tiếp trong danh sách đã gửi |
| Kiểm số lần valid | valid phải bật **đúng** số byte đã gửi, không thừa không thiếu |

## 5. Kết quả

```
== 1. Byte mẫu, gửi liền ==
  byte 1: gửi a5 (10100101) -> q=a5  PASS
  byte 2: gửi 3c (00111100) -> q=3c  PASS
  byte 3: gửi ff (11111111) -> q=ff  PASS
  byte 4: gửi 00 (00000000) -> q=00  PASS
== 2. Byte 96, nghỉ 3 chu kỳ giữa bit 4 và bit 3 ==
  byte 5: gửi 96 (10010110) -> q=96  PASS
== 3. 50 byte ngẫu nhiên, nghỉ ngẫu nhiên ==
KẾT QUẢ: PASS 55/55 byte, valid bật đúng 55 lần
```

**Kiểm chính testbench, có một phát hiện đáng nhớ:**
- Đổi chiều dịch (`{sin, q[7:1]}`, thành bit thấp trước) thì testbench báo **FAIL 48 lỗi**. Lỗi đầu tiên chỉ xuất hiện ở **byte 5** (gửi 96, nhận 69).
- **4 byte mẫu A5, 3C, FF, 00 không bắt được lỗi này**, vì cả 4 byte đều **đối xứng**: đọc xuôi hay ngược đều ra cùng mẫu bit (A5 = 1010_0101 đảo ngược vẫn là 1010_0101). Byte "đẹp, dễ nhìn" lại chính là byte che lỗi. Nếu chỉ thử 4 byte đó thì mạch sai vẫn PASS. Byte 96 và phần ngẫu nhiên mới cứu được testbench.
- Cho valid bật sớm 1 bit (`dem == 6`): **FAIL 55 lỗi** (sai ở mọi byte).

![Waveform bài 8](song.png)

**Đọc waveform** (0–490 ns, gồm 4 byte mẫu và byte 96):
- Trong mỗi byte, `q` thay đổi ở từng cạnh lên có en = 1. Với A5 thì giá trị thập phân của q lần lượt là 1, 2, 5, 10, 20, 41, 82, 165: nhân đôi rồi cộng bit mới, đúng là phép dịch trái.
- `valid` là các xung hẹp 1 chu kỳ, cách nhau 8 chu kỳ khi gửi liền.
- Byte 96: en tụt xuống 3 chu kỳ ở giữa byte. Trong đoạn đó q đứng yên dù sin vẫn đổi (bit rác).

## 6. Bài học rút ra

1. **Dịch bit trong phần cứng là nối dây, không tốn gì.** Đây cũng là lý do requantize int8 dùng `>> shift` thay cho phép chia.
2. **`<=` là thứ làm thanh ghi dịch đúng.** Đây là ví dụ rõ nhất cho quy tắc "khối có clock dùng `<=`".
3. **Dữ liệu thử "đẹp" có thể che lỗi.** Byte đối xứng không phân biệt được hai chiều dịch. Phải luôn có dữ liệu ngẫu nhiên hoặc dữ liệu không đối xứng.
4. **Tách bộ kiểm ra khối `always` riêng** (chạy song song với phần gửi): phần gửi không cần biết lúc nào kiểm, phần kiểm chỉ phản ứng khi valid = 1. Testbench lớn sau này (so với golden C) cũng tách như vậy.
5. **Liên hệ CNN:** cửa sổ trượt 3×3 trên ảnh dùng **thanh ghi dịch** (line buffer). Mỗi chu kỳ một pixel mới vào, pixel cũ dịch đi, nên luôn có sẵn 9 pixel cho 9 bộ nhân.

## 7. Câu hỏi tự kiểm

1. Muốn nhận bit thấp trước (LSB first, như UART) thì sửa dòng dịch thế nào?
2. Vì sao `dem` chỉ cần 3 bit mà vẫn đếm được 8 bit?
3. Byte nào trong 4 byte sau **bắt được** lỗi đảo chiều: 81, 18, 99, 0F?
4. Viết tách từng bit bằng `=` theo thứ tự `q[1] = q[0]; q[2] = q[1]; …` thì sau 1 cạnh lên chuyện gì xảy ra?

<details><summary>Đáp án</summary>

1. `q <= {sin, q[7:1]};`: bit mới vào q[7], dịch phải. Sau 8 bit, bit gửi đầu tiên nằm ở q[0].
2. 3 bit đếm 0..7 là đủ 8 giá trị. Sau 7, cộng 1 tràn về 0 đúng lúc bắt đầu byte mới.
3. 81 = 1000_0001 đảo ngược vẫn là 81 (đối xứng, không bắt). 18 = 0001_1000 cũng đối xứng. 99 = 1001_1001 đảo ngược là 1001_1001, cũng đối xứng. **0F** = 0000_1111 đảo ngược là 1111_0000 = F0, khác nên bắt được lỗi. Chỉ 0F bắt được.
4. q[1] nhận q[0], rồi q[2] nhận q[1] **vừa mới gán** (tức là q[0]), …, cuối cùng mọi bit đều bằng q[0]. Thanh ghi dịch biến thành "sao chép một bit ra cả 8 ô".
</details>

## Chạy lại

```bash
./chay.sh bai08_sipo
```
