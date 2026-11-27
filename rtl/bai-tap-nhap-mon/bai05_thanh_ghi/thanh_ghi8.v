// ============================================================
// thanh_ghi8.v — Bài 5: thanh ghi 8 bit có chân cho phép (enable)
// ============================================================
// Tại MỖI cạnh lên của clk:
//   rst = 1           → q = 0           (reset đồng bộ, ưu tiên cao nhất)
//   rst = 0, en = 1   → q = d           (nạp)
//   rst = 0, en = 0   → q giữ nguyên    (nhớ)
// Giữa hai cạnh lên, d đổi bao nhiêu lần q cũng không đổi.
//
// Đây là mạch TUẦN TỰ đầu tiên: có clock, có NHỚ.
// Quy tắc: trong always @(posedge clk) dùng phép gán KHÔNG CHẶN "<=".
// Phần cứng: 8 flip-flop D + 1 MUX 2:1 trước mỗi flip-flop (chọn d hay q cũ).
// Trong CNN: thanh ghi kiểu này giữ accumulator, chốt trọng số, chốt pixel.
// ============================================================

`timescale 1ns / 1ps
`default_nettype none

module thanh_ghi8 (
    input  wire       clk,
    input  wire       rst,     // reset đồng bộ, mức 1
    input  wire       en,
    input  wire [7:0] d,
    output reg  [7:0] q
);

    always @(posedge clk) begin
        if (rst)
            q <= 8'd0;
        else if (en)
            q <= d;
        // không có else: q tự giữ giá trị cũ — với flip-flop thì đây là NHỚ,
        // KHÔNG phải latch (latch chỉ sinh ra khi thiếu nhánh trong always @(*))
    end

endmodule

`default_nettype wire
