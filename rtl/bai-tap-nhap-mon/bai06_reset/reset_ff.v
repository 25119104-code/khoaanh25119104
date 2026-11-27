// ============================================================
// reset_ff.v — Bài 6: reset đồng bộ và reset bất đồng bộ
// ============================================================
// Hai thanh ghi 4 bit giống hệt nhau, chỉ khác cách reset (rst mức 1):
//
//  ff_sync  : always @(posedge clk)
//             → rst chỉ có tác dụng TẠI cạnh lên clk. rst lên giữa chu kỳ thì
//               q chờ tới cạnh lên kế tiếp mới về 0. Xung rst ngắn nằm lọt
//               giữa hai cạnh thì bị BỎ QUA.
//  ff_async : always @(posedge clk or posedge rst)
//             → rst có tác dụng NGAY, không chờ clk. Xung ngắn cũng bắt được.
//
// Phần cứng: ff_sync = flip-flop thường + cổng AND/MUX ở đầu vào D.
//            ff_async = flip-flop có chân CLR/PRE riêng (FPGA nào cũng có).
// ============================================================

`timescale 1ns / 1ps
`default_nettype none

module ff_sync (
    input  wire       clk,
    input  wire       rst,
    input  wire [3:0] d,
    output reg  [3:0] q
);
    always @(posedge clk) begin
        if (rst) q <= 4'd0;
        else     q <= d;
    end
endmodule

module ff_async (
    input  wire       clk,
    input  wire       rst,
    input  wire [3:0] d,
    output reg  [3:0] q
);
    // "posedge rst" trong danh sách nhạy → khối chạy ngay khi rst lên.
    // Bên trong PHẢI kiểm rst trước: đó là cách công cụ tổng hợp nhận ra chân CLR.
    always @(posedge clk or posedge rst) begin
        if (rst) q <= 4'd0;
        else     q <= d;
    end
endmodule

`default_nettype wire
