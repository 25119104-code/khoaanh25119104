// ============================================================
// alu4.v — Bài 4: bộ tính toán (ALU) 4 bit
// ============================================================
// Vào : a[3:0], b[3:0] (số không dấu 0..15), op[2:0] chọn phép.
// Ra  : y[3:0] kết quả, c cờ nhớ/mượn/bit bị đẩy ra, z cờ zero (y == 0).
//
//  op  | phép      | y                | c
//  000 | ADD       | (a + b) mod 16   | 1 nếu a + b ≥ 16 (tràn)
//  001 | SUB       | (a − b) mod 16   | 1 nếu a < b (phải mượn)
//  010 | AND       | a & b            | 0
//  011 | OR        | a | b            | 0
//  100 | XOR       | a ^ b            | 0
//  101 | NOT a     | ~a               | 0
//  110 | SHL a     | a << 1           | a[3] (bit bị đẩy ra)
//  111 | SHR a     | a >> 1           | a[0] (bit bị đẩy ra)
//
// Mạch TỔ HỢP. Quy tắc của đề: không #delay trong RTL; always @(*) gán đủ
// mọi đầu ra ở mọi nhánh (gán mặc định đầu khối + default) → không latch.
// ============================================================

`timescale 1ns / 1ps
`default_nettype none

module alu4 (
    input  wire [3:0] a,
    input  wire [3:0] b,
    input  wire [2:0] op,
    output reg  [3:0] y,
    output reg        c,
    output wire       z
);

    localparam OP_ADD = 3'b000, OP_SUB = 3'b001, OP_AND = 3'b010, OP_OR  = 3'b011,
               OP_XOR = 3'b100, OP_NOT = 3'b101, OP_SHL = 3'b110, OP_SHR = 3'b111;

    always @(*) begin
        // Gán mặc định trước: nhánh nào không nhắc tới y/c vẫn có giá trị
        y = 4'd0;
        c = 1'b0;
        case (op)
            OP_ADD: {c, y} = {1'b0, a} + {1'b0, b};   // cộng 5 bit, bit 4 là nhớ
            OP_SUB: begin
                        y = a - b;                    // tự quấn vòng mod 16 (bù 2)
                        c = (a < b);                  // mượn
                    end
            OP_AND: y = a & b;
            OP_OR : y = a | b;
            OP_XOR: y = a ^ b;
            OP_NOT: y = ~a;
            OP_SHL: {c, y} = {a, 1'b0};               // c = a[3], y = a << 1
            OP_SHR: begin
                        y = {1'b0, a[3:1]};           // a >> 1
                        c = a[0];
                    end
            default: begin y = 4'd0; c = 1'b0; end
        endcase
    end

    assign z = (y == 4'd0);

endmodule

`default_nettype wire
