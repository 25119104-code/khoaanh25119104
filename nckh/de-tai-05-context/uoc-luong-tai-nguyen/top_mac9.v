// Vỏ đo tài nguyên cho 9 bộ nhân song song: thanh ghi dịch 144 bit cấp a, b; acc gom XOR ra 1 LED
module top_mac9 (input wire clk, input wire rst, output wire led);
  reg [15:0] lfsr = 16'hACE1;
  reg [143:0] sr = 0;        // thanh ghi dịch cấp 144 bit dữ liệu cho 9 cặp a, b
  always @(posedge clk) begin
    lfsr <= {lfsr[14:0], lfsr[15]^lfsr[13]^lfsr[12]^lfsr[10]};
    sr   <= {sr[127:0], lfsr};
  end
  wire signed [23:0] acc;
  mac9 u (.clk(clk), .clr(rst), .en(1'b1), .a_flat(sr[71:0]), .b_flat(sr[143:72]), .acc(acc));
  assign led = ^acc;
endmodule
