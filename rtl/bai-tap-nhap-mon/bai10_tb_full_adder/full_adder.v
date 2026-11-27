// ============================================================
// full_adder.v — Bài 10: bản sao NGUYÊN VẸN từ Bài 2 (mạch cần kiểm)
// ============================================================
// Cộng 3 bit a + b + cin, ra 2 bit {cout, sum}.
//
//     sum  = a XOR b XOR cin          (bit thấp: lẻ số bit 1 thì sum = 1)
//     cout = a·b + cin·(a XOR b)      (bit cao: có từ 2 bit 1 trở lên thì nhớ)
//
// Mạch TỔ HỢP: không clock, không nhớ.
// Ghép nhiều full adder nối tiếp (cout bài trước → cin bài sau) thành bộ cộng
// nhiều bit — chính là bộ cộng trong accumulator của MAC sau này.
// ============================================================

`timescale 1ns / 1ps
`default_nettype none

module full_adder (
    input  wire a,
    input  wire b,
    input  wire cin,
    output wire sum,
    output wire cout
);

    wire p;                 // p = a XOR b: "lan truyền" (propagate)

    assign p    = a ^ b;
    assign sum  = p ^ cin;
    assign cout = (a & b) | (cin & p);   // a·b: "sinh nhớ" (generate)

endmodule

`default_nettype wire
