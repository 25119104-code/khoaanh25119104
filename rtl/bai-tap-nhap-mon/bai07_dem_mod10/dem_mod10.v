// ============================================================
// dem_mod10.v — Bài 7: bộ đếm modulo-10 và bộ chia xung
// ============================================================
// (a) dem_mod10: đếm 0,1,...,9,0,1,... mỗi cạnh lên khi en = 1.
//     tc (terminal count) = 1 trong chu kỳ q = 9 và en = 1, tức là chu kỳ
//     ngay trước khi quay về 0 → dùng làm "nhớ" để nối tầng đếm hàng chục.
//
// (b) chia_xung #(N): từ clk tạo
//     - tick    : xung rộng 1 chu kỳ clk, cứ N chu kỳ lặp lại một lần
//     - clk_out : sóng vuông chu kỳ N lần clk, độ rộng xung 50 % (N chẵn)
//     Trên FPGA nên dùng "tick" làm chân enable cho mạch khác, KHÔNG nên lấy
//     clk_out làm clock (clock sinh từ logic đi đường thường, lệch pha, khó
//     phân tích timing). clk_out ở đây để quan sát / xuất ra chân LED.
// ============================================================

`timescale 1ns / 1ps
`default_nettype none

module dem_mod10 (
    input  wire       clk,
    input  wire       rst,      // reset đồng bộ, mức 1
    input  wire       en,
    output reg  [3:0] q,
    output wire       tc
);
    always @(posedge clk) begin
        if (rst)
            q <= 4'd0;
        else if (en) begin
            if (q == 4'd9) q <= 4'd0;    // tới 9 thì quay về 0 (không để chạy lên 10..15)
            else           q <= q + 4'd1;
        end
    end

    assign tc = en & (q == 4'd9);
endmodule

module chia_xung #(
    parameter integer N = 10            // hệ số chia, chẵn, ≥ 2
) (
    input  wire clk,
    input  wire rst,
    output reg  tick,
    output reg  clk_out
);
    // $clog2: số bit vừa đủ để đếm tới N−1 (N = 10 → 4 bit)
    reg [$clog2(N)-1:0] dem;

    always @(posedge clk) begin
        if (rst) begin
            dem     <= 0;
            tick    <= 1'b0;
            clk_out <= 1'b0;
        end else begin
            tick <= 1'b0;                         // mặc định: không có tick
            if (dem == N - 1) begin
                dem  <= 0;
                tick <= 1'b1;
            end else
                dem <= dem + 1'b1;
            // đảo clk_out mỗi N/2 chu kỳ → chu kỳ ra = N chu kỳ vào
            if (dem == N/2 - 1 || dem == N - 1)
                clk_out <= ~clk_out;
        end
    end
endmodule

`default_nettype wire
