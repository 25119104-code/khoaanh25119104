// ============================================================
// tb_full_adder.v — Testbench tự kiểm tra cho Bài 2
// ============================================================
// Kiểm VÉT CẠN: 3 đầu vào → đủ 8 tổ hợp, không bỏ sót trường hợp nào.
// Đáp án lấy từ bảng chân trị viết TAY theo định nghĩa phép cộng
// (đếm số bit 1), không chép biểu thức XOR/AND của mạch.
// ============================================================

`timescale 1ns / 1ps
`default_nettype none

module tb_full_adder;

    reg  a, b, cin;
    wire sum, cout;

    full_adder dut (.a(a), .b(b), .cin(cin), .sum(sum), .cout(cout));

    // Bảng chân trị viết tay. Bit thứ i ứng với {a,b,cin} = i
    //    i  :  7   6   5   4   3   2   1   0
    // abcin : 111 110 101 100 011 010 001 000
    // tổng  :  3   2   2   1   2   1   1   0
    // sum   :  1   0   0   1   0   1   1   0
    // cout  :  1   1   1   0   1   0   0   0
    localparam [7:0] SUM_MD  = 8'b1001_0110;
    localparam [7:0] COUT_MD = 8'b1110_1000;

    integer i;
    integer so_sai = 0;

    initial begin
        $dumpfile("song.vcd");
        $dumpvars(0, tb_full_adder);

        $display(" a b cin | cout sum | mong đợi | kết quả");
        for (i = 0; i < 8; i = i + 1) begin
            {a, b, cin} = i[2:0];
            #10;
            $display(" %b %b  %b  |  %b    %b  |   %b  %b   | %s",
                     a, b, cin, cout, sum, COUT_MD[i], SUM_MD[i],
                     (sum === SUM_MD[i] && cout === COUT_MD[i]) ? "PASS" : "FAIL");
            if (sum !== SUM_MD[i] || cout !== COUT_MD[i]) so_sai = so_sai + 1;
        end

        if (so_sai == 0) $display("KẾT QUẢ: PASS 8/8 tổ hợp");
        else             $display("KẾT QUẢ: FAIL %0d/8 tổ hợp", so_sai);
        $finish;
    end

endmodule

`default_nettype wire
