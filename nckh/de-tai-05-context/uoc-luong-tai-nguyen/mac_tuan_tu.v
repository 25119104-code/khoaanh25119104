// MAC dùng bộ nhân dịch-cộng tuần tự cho int8 CÓ DẤU: 1 tích 8×8 mất 8 chu kỳ (+1 chu kỳ nạp toán hạng),
// không cần bộ nhân song song.
// Bù 2: b = −b7·2^7 + Σ(i<7) b_i·2^i → 7 tích riêng đầu được CỘNG, tích riêng của bit dấu b7 bị TRỪ.
// mc = a mở rộng dấu lên 16 bit, dịch trái mỗi chu kỳ. Kiểm đúng cả 65.536 cặp (a, b): tb_mac_tuan_tu.v
module mac_tuan_tu (input wire clk, input wire rst, input wire start,
                    input wire signed [7:0] a, input wire signed [7:0] b,
                    output reg signed [23:0] acc, output reg xong);
  reg signed [15:0] mc;  reg [7:0] mp;  reg [3:0] dem;  reg signed [15:0] tich;
  wire signed [15:0] rieng = (dem == 1) ? -mc : mc;   // dem == 1: đang xét bit dấu b7
  always @(posedge clk) begin
    if (rst) begin acc <= 0; xong <= 0; dem <= 0; end
    else if (start && dem == 0) begin mc <= {{8{a[7]}}, a}; mp <= b; tich <= 0; dem <= 8; xong <= 0; end
    else if (dem != 0) begin
      if (mp[0]) tich <= tich + rieng;
      mc <= mc <<< 1;  mp <= mp >> 1;  dem <= dem - 1;
      if (dem == 1) begin acc <= acc + (mp[0] ? tich + rieng : tich); xong <= 1; end
    end else xong <= 0;
  end
endmodule
module top_tt (input wire clk, input wire rst, output wire led);
  reg [15:0] lfsr = 16'hACE1;
  always @(posedge clk) lfsr <= {lfsr[14:0], lfsr[15]^lfsr[13]^lfsr[12]^lfsr[10]};
  wire signed [23:0] acc; wire xong;
  mac_tuan_tu u (.clk(clk), .rst(rst), .start(1'b1), .a(lfsr[7:0]), .b(lfsr[15:8]), .acc(acc), .xong(xong));
  assign led = ^acc ^ xong;
endmodule
