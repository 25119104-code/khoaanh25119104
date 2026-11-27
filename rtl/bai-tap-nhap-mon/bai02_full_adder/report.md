# Bài 2 — Bộ cộng toàn phần 1 bit (Full Adder)

**Công cụ:** Icarus Verilog 12 + `tools/ve_song.py` (Vivado không cài được trên Mac M2; code giữ nguyên, mở bằng Vivado vẫn chạy).

## 1. Đề bài và tín hiệu

Cộng 3 bit `a + b + cin`, kết quả từ 0 đến 3 nên cần 2 bit ra: `cout` (bit cao, số nhớ) và `sum` (bit thấp).

| Tín hiệu | Hướng | Độ rộng | Ý nghĩa |
|---|---|---|---|
| a, b | vào | 1 bit | hai bit cần cộng |
| cin | vào | 1 bit | số nhớ từ cột thấp hơn |
| sum | ra | 1 bit | bit tổng |
| cout | ra | 1 bit | số nhớ sang cột cao hơn |

## 2. Bảng chân trị

| a | b | cin | a+b+cin | cout | sum |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 |
| 0 | 0 | 1 | 1 | 0 | 1 |
| 0 | 1 | 0 | 1 | 0 | 1 |
| 0 | 1 | 1 | 2 | 1 | 0 |
| 1 | 0 | 0 | 1 | 0 | 1 |
| 1 | 0 | 1 | 2 | 1 | 0 |
| 1 | 1 | 0 | 2 | 1 | 0 |
| 1 | 1 | 1 | 3 | 1 | 1 |

Đọc bảng theo cách đếm số bit 1:
- `sum = 1` khi có **lẻ** bit 1 (1 hoặc 3 bit), tức là `sum = a ⊕ b ⊕ cin`.
- `cout = 1` khi có **từ 2 bit 1 trở lên**: `cout = a·b + cin·(a ⊕ b)`. Viết cách khác cũng đúng: `a·b + a·cin + b·cin` (hàm "đa số").

## 3. RTL — `full_adder.v`

```verilog
wire p;                              // p = a XOR b
assign p    = a ^ b;
assign sum  = p ^ cin;
assign cout = (a & b) | (cin & p);
```

- `p = a ⊕ b` gọi là **propagate** (lan truyền): nếu p = 1 thì số nhớ cin đi thẳng ra cout. `a·b` gọi là **generate** (sinh nhớ): a và b đều bằng 1 thì có nhớ, không cần cin.
- Dây trung gian `p` được dùng 2 lần (cho sum và cout), viết ra một lần cho gọn. Phần cứng chỉ có 1 cổng XOR cho p.
- Nối nhiều full adder thành chuỗi (cout của bit i vào cin của bit i+1) ta được bộ cộng nhiều bit (ripple-carry adder). Bộ cộng trong accumulator của MAC sau này chính là thứ này, chỉ dài 20 bit.

## 4. Testbench — `tb_full_adder.v`

- **Vét cạn:** có 3 bit vào nên chỉ có 8 tổ hợp, thử hết cả 8 là chứng minh mạch đúng, không phải "chắc là đúng".
- **Đáp án viết tay** theo bảng chân trị: `SUM_MD = 8'b1001_0110`, `COUT_MD = 8'b1110_1000` (bit thứ i ứng với `{a,b,cin} = i`). Không chép lại biểu thức XOR/AND của mạch.
- So cả 2 đầu ra bằng `!==`, nên ra x hoặc z cũng bị tính là sai.

## 5. Kết quả

```
 a b cin | cout sum | mong đợi | kết quả
 0 0  0  |  0    0  |   0  0   | PASS
 0 0  1  |  0    1  |   0  1   | PASS
 0 1  0  |  0    1  |   0  1   | PASS
 0 1  1  |  1    0  |   1  0   | PASS
 1 0  0  |  0    1  |   0  1   | PASS
 1 0  1  |  1    0  |   1  0   | PASS
 1 1  0  |  1    0  |   1  0   | PASS
 1 1  1  |  1    1  |   1  1   | PASS
KẾT QUẢ: PASS 8/8 tổ hợp
```

**Kiểm chính testbench** (`tools/kiem_dot_bien.py`): sửa sai mạch thành `cout = a & b` (quên nhánh cin) thì testbench báo **FAIL 2/8**, đúng 2 dòng `011` và `101`, là 2 dòng có nhớ nhờ cin.

![Waveform bài 2](song.png)

**Đọc waveform:** mỗi đoạn 10 ns là một tổ hợp, a đổi chậm nhất, cin đổi nhanh nhất.
- `sum` lên xuống liên tục vì nó đổi mỗi khi **một** đầu vào bất kỳ đổi (tính chất của XOR).
- `cout` = 1 từ 30 ns trở đi, trừ đoạn 40–50 ns (`100`: chỉ có 1 bit 1).
- 70–80 ns (`111`): cả cout và sum đều bằng 1, tức là 3 = `11`₂.

## 6. Bài học rút ra

1. **Bảng chân trị → biểu thức:** nhìn theo "đếm số bit 1" sẽ ra ngay sum = XOR (tính chẵn lẻ) và cout = hàm đa số. Không cần bìa Karnaugh.
2. **Dây trung gian (`wire p`)** giúp RTL gần với sơ đồ mạch hơn, và dùng lại được ở nhiều chỗ.
3. **Vét cạn là chứng minh:** với mạch tổ hợp ít đầu vào, chạy hết mọi tổ hợp là đủ khẳng định đúng. Mạch nhiều đầu vào (Bài 4: 11 bit, 2.048 tổ hợp) vẫn vét cạn được. Tới 32 bit thì không, phải dùng ngẫu nhiên.
4. **Full adder là viên gạch của mọi bộ cộng:** accumulator 20 bit trong MAC của CNN là 20 full adder nối nhớ (công cụ tổng hợp có thể chọn cấu trúc nhanh hơn, nhưng chức năng giống hệt).

## 7. Câu hỏi tự kiểm

1. Vì sao `sum` lại là XOR của 3 bit?
2. Hai cách viết `cout` (`a·b + cin·(a⊕b)` và `a·b + a·cin + b·cin`) có cho cùng kết quả không? Kiểm ở dòng nào thì dễ thấy?
3. Muốn cộng 2 số 4 bit thì nối bao nhiêu full adder, cin của bit 0 nối vào đâu?
4. Nếu testbench chỉ thử 4 dòng đầu (a = 0) thì lỗi "quên nhánh cin" có bị bắt không?

<details><summary>Đáp án (tự làm trước rồi mới mở)</summary>

1. XOR của nhiều bit = 1 khi số bit 1 là số lẻ. Bit thấp của tổng cũng = 1 khi tổng lẻ, mà tổng lẻ đúng khi số bit 1 lẻ.
2. Giống nhau. Khác biệt chỉ có thể xuất hiện ở dòng `111`: cách 1 cho `1 + 1·0 = 1`, cách 2 cho `1 + 1 + 1 = 1`. Cả hai đều ra 1.
3. 4 full adder. cin của bit 0 nối 0 (phép cộng), cout của bit 3 là bit thứ 5 của tổng (cờ tràn).
4. Có, nhưng chỉ nhờ dòng `011` (a = 0, b = 1, cin = 1 → đúng phải có nhớ). Đó là lý do nên thử hết, không thử "vài dòng đại diện".
</details>

## Chạy lại

```bash
cd ~/mnist-digit-project/rtl/bai-tap-nhap-mon
./chay.sh bai02_full_adder
```
