// Vỏ đo tài nguyên: LFSR sinh a, b; acc gom XOR ra 1 LED để công cụ không xoá logic
module top_mac1 (input wire clk, input wire rst, output wire led);
  reg [15:0] lfsr = 16'hACE1;
  always @(posedge clk) lfsr <= {lfsr[14:0], lfsr[15]^lfsr[13]^lfsr[12]^lfsr[10]};
  wire signed [23:0] acc;
  mac1 u (.clk(clk), .clr(rst), .en(1'b1), .a(lfsr[7:0]), .b(lfsr[15:8]), .acc(acc));
  assign led = ^acc;
endmodule
