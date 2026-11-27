// ============================================================
// fa_dot_bien.v — Bài 10: 4 bản full adder CỐ TÌNH SAI ("đột biến")
// ============================================================
// Dùng để kiểm chính TESTBENCH: một testbench tốt phải báo FAIL với cả 4 bản.
// Nếu bản nào vẫn PASS, testbench có lỗ hổng (thiếu tổ hợp, so lỏng, ...).
// Mỗi bản là một lỗi hay gặp khi viết tay:
//   dot_bien1: quên nhánh cin trong cout         → sai 2/8 tổ hợp
//   dot_bien2: sum quên cin                       → sai 4/8 tổ hợp
//   dot_bien3: cout viết thành OR 3 bit           → sai 3/8 tổ hợp
//   dot_bien4: cout sót dây, để trống (ra z)      → chỉ === mới bắt được
// ============================================================

`timescale 1ns / 1ps
`default_nettype none

module fa_dot_bien1 (input wire a, b, cin, output wire sum, cout);
    assign sum  = a ^ b ^ cin;
    assign cout = a & b;                 // LỖI: thiếu cin·(a^b)
endmodule

module fa_dot_bien2 (input wire a, b, cin, output wire sum, cout);
    assign sum  = a ^ b;                 // LỖI: thiếu ^ cin
    assign cout = (a & b) | (cin & (a ^ b));
endmodule

module fa_dot_bien3 (input wire a, b, cin, output wire sum, cout);
    assign sum  = a ^ b ^ cin;
    assign cout = a | b | cin;           // LỖI: "có ít nhất 1 bit" thay vì "ít nhất 2 bit"
endmodule

module fa_dot_bien4 (input wire a, b, cin, output wire sum, output wire cout);
    assign sum  = a ^ b ^ cin;
    // LỖI: quên gán cout → cout = z (không ai lái)
endmodule

`default_nettype wire
