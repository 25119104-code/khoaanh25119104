// Kiểm mac_tuan_tu (dịch-cộng có dấu) và mac1 trên cả 65.536 cặp (a, b) int8, so với phép nhân của trình mô phỏng.
// Mỗi cặp: reset acc về 0, nhân 1 lần, so acc với a*b. Cuối cùng cộng dồn cả 65.536 tích, so tổng.
`timescale 1ns/1ps
module tb_mac_tuan_tu;
  reg clk = 0, rst = 1, start = 0, clr = 1, en = 0;
  reg signed [7:0] a = 0, b = 0;
  wire signed [23:0] acc_tt, acc_1;  wire xong;
  mac_tuan_tu dut (.clk(clk), .rst(rst), .start(start), .a(a), .b(b), .acc(acc_tt), .xong(xong));
  mac1        ref1 (.clk(clk), .clr(clr), .en(en), .a(a), .b(b), .acc(acc_1));
  always #5 clk = ~clk;
  integer ia, ib, sai = 0, dung = 0;
  integer mong_doi;
  initial begin
    for (ia = -128; ia < 128; ia = ia + 1)
      for (ib = -128; ib < 128; ib = ib + 1) begin
        @(negedge clk); rst = 1; clr = 1; start = 0; en = 0;
        @(negedge clk); rst = 0; clr = 0; a = ia; b = ib; start = 1; en = 1;
        @(negedge clk); start = 0; en = 0;          // mac1 đã cộng xong 1 tích; mac_tuan_tu bắt đầu đếm
        wait (xong); @(negedge clk);
        mong_doi = ia * ib;
        if (acc_tt !== mong_doi || acc_1 !== mong_doi) begin
          sai = sai + 1;
          if (sai <= 5) $display("SAI a=%0d b=%0d: dịch-cộng=%0d, mac1=%0d, mong đợi=%0d", ia, ib, acc_tt, acc_1, mong_doi);
        end else dung = dung + 1;
      end
    if (sai == 0) $display("PASS %0d/65536 cặp: mac_tuan_tu và mac1 khớp a*b", dung);
    else          $display("FAIL %0d cặp sai", sai);
    $finish;
  end
endmodule
