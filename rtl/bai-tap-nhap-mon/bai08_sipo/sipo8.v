// ============================================================
// sipo8.v — Bài 8: thanh ghi dịch vào nối tiếp, ra song song (SIPO) 8 bit
// ============================================================
// Mỗi cạnh lên có en = 1: dịch q sang trái 1 bit, bit mới sin vào q[0].
//     q <= {q[6:0], sin}
// Gửi 1 byte theo thứ tự BIT CAO TRƯỚC (MSB first): sau 8 lần dịch,
// bit gửi đầu tiên nằm ở q[7] → q chính là byte đã gửi.
// valid = 1 đúng 1 chu kỳ, ngay sau lần dịch thứ 8 (đủ 1 byte).
//
// Phần cứng: 8 flip-flop nối thành chuỗi + bộ đếm 3 bit đếm số bit đã nhận.
// Đây là nửa "nhận" của UART/SPI: dữ liệu đi trên 1 dây, gom lại thành byte.
// ============================================================

`timescale 1ns / 1ps
`default_nettype none

module sipo8 (
    input  wire       clk,
    input  wire       rst,     // reset đồng bộ, mức 1
    input  wire       en,      // 1 = có bit mới trên sin, dịch vào
    input  wire       sin,
    output reg  [7:0] q,
    output reg        valid
);
    reg [2:0] dem;             // số bit đã nhận trong byte hiện tại (0..7)

    always @(posedge clk) begin
        if (rst) begin
            q     <= 8'd0;
            dem   <= 3'd0;
            valid <= 1'b0;
        end else begin
            valid <= 1'b0;
            if (en) begin
                q   <= {q[6:0], sin};
                dem <= dem + 3'd1;           // 7 + 1 = 0: tự quay vòng (3 bit)
                if (dem == 3'd7) valid <= 1'b1;
            end
        end
    end
endmodule

`default_nettype wire
