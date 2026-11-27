// ============================================================
// fsm_101.v — Bài 9: máy trạng thái (FSM) phát hiện chuỗi "101"
// ============================================================
// Mỗi cạnh lên clk nhận 1 bit x. Báo y = 1 khi 3 bit gần nhất là 1, 0, 1.
// Cho phép CHỒNG LẤN: chuỗi 1 0 1 0 1 có 2 lần "101" (bit 3 dùng chung).
//
// Hai kiểu FSM, cùng đề:
//  fsm_101_moore: y chỉ phụ thuộc TRẠNG THÁI → cần 4 trạng thái, y bật trễ
//                 1 chu kỳ (bật trong chu kỳ SAU cạnh lên nhận bit "1" cuối).
//  fsm_101_mealy: y phụ thuộc trạng thái VÀ đầu vào x hiện tại → 3 trạng thái,
//                 y bật ngay trong chu kỳ x = 1 cuối đang có mặt.
//
// Cấu trúc 3 khối chuẩn của FSM (dùng cho mọi FSM sau này, kể cả khối điều
// khiển CNN):
//   (1) thanh ghi trạng thái   : always @(posedge clk)  — dùng "<="
//   (2) logic trạng thái kế    : always @(*)            — dùng "=", có default
//   (3) logic đầu ra           : assign / always @(*)
// ============================================================

`timescale 1ns / 1ps
`default_nettype none

module fsm_101_moore (
    input  wire clk,
    input  wire rst,     // reset đồng bộ, mức 1
    input  wire x,
    output wire y
);
    // Tên trạng thái = phần cuối chuỗi đã nhận còn có ích cho "101"
    localparam [1:0] S0   = 2'd0,   // chưa có gì (hoặc vừa nhận 0 vô ích)
                     S1   = 2'd1,   // ...1
                     S10  = 2'd2,   // ...10
                     S101 = 2'd3;   // ...101  → y = 1

    reg [1:0] tt, tt_ke;            // trạng thái hiện tại, trạng thái kế

    // (1) thanh ghi trạng thái
    always @(posedge clk) begin
        if (rst) tt <= S0;
        else     tt <= tt_ke;
    end

    // (2) logic trạng thái kế
    always @(*) begin
        tt_ke = S0;                         // mặc định, tránh latch
        case (tt)
            S0:   tt_ke = x ? S1   : S0;
            S1:   tt_ke = x ? S1   : S10;   // 11 → vẫn còn "1" dùng được
            S10:  tt_ke = x ? S101 : S0;    // 100 → mất hết
            S101: tt_ke = x ? S1   : S10;   // chồng lấn: 1010 → còn "10"; 1011 → còn "1"
            default: tt_ke = S0;
        endcase
    end

    // (3) đầu ra Moore: chỉ nhìn trạng thái
    assign y = (tt == S101);
endmodule

module fsm_101_mealy (
    input  wire clk,
    input  wire rst,
    input  wire x,
    output wire y
);
    localparam [1:0] S0 = 2'd0, S1 = 2'd1, S10 = 2'd2;

    reg [1:0] tt, tt_ke;

    always @(posedge clk) begin
        if (rst) tt <= S0;
        else     tt <= tt_ke;
    end

    always @(*) begin
        tt_ke = S0;
        case (tt)
            S0:  tt_ke = x ? S1 : S0;
            S1:  tt_ke = x ? S1 : S10;
            S10: tt_ke = x ? S1 : S0;       // vừa thấy 101: "1" cuối thành đầu chuỗi mới
            default: tt_ke = S0;
        endcase
    end

    // đầu ra Mealy: trạng thái "10" VÀ đầu vào đang là 1
    assign y = (tt == S10) & x;
endmodule

`default_nettype wire
