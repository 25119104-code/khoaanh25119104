// 1 bộ MAC int8: acc += a*b (tích 16 bit có dấu, acc 24 bit)
// acc 24 bit: trường hợp xấu nhất IC = 16, K = 3 → 144 tích × 16.384 = 2.359.296 cần 23 bit có dấu,
// cộng thêm bias (giới hạn 23 bit có dấu) vẫn < 2^23. Xem mục "Bề rộng accumulator" của tinh_kha_thi.py.
module mac1 (input wire clk, input wire clr, input wire en,
             input wire signed [7:0] a, input wire signed [7:0] b,
             output reg signed [23:0] acc);
  always @(posedge clk)
    if (clr) acc <= 24'sd0;
    else if (en) acc <= acc + a * b;
endmodule
