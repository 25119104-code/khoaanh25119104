// ============================================================
// tb_alu4.v — Testbench tự kiểm tra cho Bài 4
// ============================================================
// Ba kiểu kiểm:
//  1. CA BIÊN (directed): các tình huống dễ sai — tràn 15+1, mượn 0−1, kết quả
//     bằng 0, dịch đẩy bit ra. In từng dòng để đọc được.
//  2. VÉT CẠN: 16 × 16 × 8 = 2.048 tổ hợp, so với MÔ HÌNH THAM CHIẾU.
//  3. Thử op ngoài bảng không có (op 3 bit dùng đủ 8 mã) → bỏ qua.
//
// Mô hình tham chiếu viết theo ĐỊNH NGHĨA bằng số nguyên (cộng trừ thường rồi
// lấy mod 16; phép logic tính TỪNG BIT bằng if) — khác hẳn cách mạch viết,
// nên mạch sai thì tham chiếu không "sai theo".
// ============================================================

`timescale 1ns / 1ps
`default_nettype none

module tb_alu4;

    reg  [3:0] a, b;
    reg  [2:0] op;
    wire [3:0] y;
    wire       c, z;

    alu4 dut (.a(a), .b(b), .op(op), .y(y), .c(c), .z(z));

    // ---------- mô hình tham chiếu ----------
    integer ry, rc, k, ba, bb, bit_ra;
    task tham_chieu;
        input integer A, B, OP;
        begin
            ry = 0; rc = 0;
            case (OP)
                0: begin ry = (A + B) % 16; rc = (A + B >= 16); end
                1: begin ry = (A - B + 16) % 16; rc = (A < B); end
                2,3,4,5: begin
                    for (k = 0; k < 4; k = k + 1) begin
                        ba = (A / (1 << k)) % 2;          // bit thứ k của A
                        bb = (B / (1 << k)) % 2;
                        if      (OP == 2) bit_ra = (ba == 1 && bb == 1);
                        else if (OP == 3) bit_ra = (ba == 1 || bb == 1);
                        else if (OP == 4) bit_ra = (ba != bb);
                        else              bit_ra = (ba == 0);
                        ry = ry + bit_ra * (1 << k);
                    end
                end
                6: begin ry = (A * 2) % 16; rc = (A >= 8); end
                7: begin ry = A / 2;        rc = A % 2;    end
            endcase
        end
    endtask

    integer i, so_sai, so_ca;
    reg [8*4-1:0] ten [0:7];

    task kiem;          // đặt đầu vào, chờ, so, đếm lỗi; in nếu in_ra = 1
        input [3:0] A, B;
        input [2:0] OP;
        input       in_ra;
        begin
            a = A; b = B; op = OP;
            #5;
            tham_chieu(A, B, OP);
            so_ca = so_ca + 1;
            if (y !== ry[3:0] || c !== rc[0] || z !== (ry == 0)) begin
                so_sai = so_sai + 1;
                $display("  FAIL %s a=%0d b=%0d: y=%0d c=%b z=%b | mong đợi y=%0d c=%0d z=%0d",
                         ten[OP], A, B, y, c, z, ry, rc, (ry == 0));
            end else if (in_ra)
                $display("  %s a=%2d b=%2d -> y=%2d c=%b z=%b  PASS", ten[OP], A, B, y, c, z);
        end
    endtask

    initial begin
        ten[0] = "ADD"; ten[1] = "SUB"; ten[2] = "AND"; ten[3] = " OR";
        ten[4] = "XOR"; ten[5] = "NOT"; ten[6] = "SHL"; ten[7] = "SHR";
        so_sai = 0; so_ca = 0;
        $dumpfile("song.vcd");
        $dumpvars(0, tb_alu4);

        $display("== 1. Ca biên ==");
        kiem( 3,  4, 0, 1);   // cộng thường
        kiem(15,  1, 0, 1);   // tràn: 16 → y=0, c=1, z=1
        kiem(15, 15, 0, 1);   // tràn lớn nhất: 30 → y=14, c=1
        kiem( 7,  7, 1, 1);   // trừ ra 0 → z=1
        kiem( 0,  1, 1, 1);   // mượn: −1 → y=15, c=1
        kiem( 9,  3, 1, 1);
        kiem(12, 10, 2, 1);   // 1100 & 1010 = 1000
        kiem(12, 10, 3, 1);   // 1110
        kiem(12, 10, 4, 1);   // 0110
        kiem(12,  0, 5, 1);   // ~1100 = 0011
        kiem( 9,  0, 6, 1);   // 1001 << 1 = 0010, đẩy ra 1
        kiem( 9,  0, 7, 1);   // 1001 >> 1 = 0100, đẩy ra 1

        $dumpoff;   // ngừng ghi sóng: 2.048 tổ hợp vẽ ra thì không đọc nổi, sóng chỉ giữ phần ca biên
        $display("== 2. Vét cạn 2.048 tổ hợp ==");
        for (i = 0; i < 2048; i = i + 1)
            kiem(i[10:7], i[6:3], i[2:0], 0);

        if (so_sai == 0) $display("KẾT QUẢ: PASS %0d/%0d phép thử", so_ca, so_ca);
        else             $display("KẾT QUẢ: FAIL %0d/%0d phép thử", so_sai, so_ca);
        $finish;
    end

endmodule

`default_nettype wire
