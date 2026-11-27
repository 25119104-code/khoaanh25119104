// 9 bộ nhân song song + cây cộng: 1 điểm conv 3x3 mỗi chu kỳ
// tong 20 bit đủ cho 9 tích (9 × 16.384 = 147.456 < 2^19); acc 24 bit như mac1 (cộng dồn qua tối đa 16 kênh vào)
module mac9 (input wire clk, input wire clr, input wire en,
             input wire [71:0] a_flat, input wire [71:0] b_flat,
             output reg signed [23:0] acc);
  integer i;
  reg signed [19:0] tong;
  always @(*) begin
    tong = 0;
    for (i = 0; i < 9; i = i + 1)
      tong = tong + $signed(a_flat[i*8 +: 8]) * $signed(b_flat[i*8 +: 8]);
  end
  always @(posedge clk)
    if (clr) acc <= 24'sd0;
    else if (en) acc <= acc + tong;
endmodule
