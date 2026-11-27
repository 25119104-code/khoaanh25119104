// ============================================================
// mux_decoder.v — Bài 3: MUX 4:1 và bộ giải mã (decoder) 2:4
// ============================================================
// MUX 4:1   : chọn 1 trong 4 đầu vào d[3:0] theo sel[1:0]  →  y = d[sel]
// Decoder 2:4: có chân cho phép en. en = 1 thì bật đúng 1 bit y[a] (one-hot),
//             en = 0 thì y = 0000.
//
// Cả hai là mạch TỔ HỢP, viết bằng always @(*) + case để luyện quy tắc:
//   (1) always @(*) : tự nhạy với MỌI tín hiệu đọc trong khối.
//   (2) Gán đủ mọi nhánh (có default) → không sinh LATCH.
//   (3) Trong mạch tổ hợp dùng phép gán chặn "=".
// ============================================================

`timescale 1ns / 1ps
`default_nettype none

module mux4to1 (
    input  wire [3:0] d,
    input  wire [1:0] sel,
    output reg        y        // "reg" chỉ vì được gán trong always, KHÔNG phải thanh ghi
);
    always @(*) begin
        case (sel)
            2'd0:    y = d[0];
            2'd1:    y = d[1];
            2'd2:    y = d[2];
            2'd3:    y = d[3];
            default: y = 1'b0;   // sel = x/z khi mô phỏng; phần cứng không bao giờ vào đây
        endcase
    end
endmodule

module decoder2to4 (
    input  wire       en,
    input  wire [1:0] a,
    output reg  [3:0] y
);
    always @(*) begin
        y = 4'b0000;             // gán mặc định TRƯỚC → nhánh nào quên gán cũng không thành latch
        if (en) begin
            case (a)
                2'd0:    y = 4'b0001;
                2'd1:    y = 4'b0010;
                2'd2:    y = 4'b0100;
                2'd3:    y = 4'b1000;
                default: y = 4'b0000;
            endcase
        end
    end
endmodule

`default_nettype wire
