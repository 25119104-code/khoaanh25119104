// ============================================================
// tb_full_adder_tu_kiem.v — Bài 10: testbench TỰ KIỂM TRA cho Full Adder
// ============================================================
// Khác Bài 2 ở chỗ testbench được viết "đúng nghề" hơn:
//  1. MÔ HÌNH THAM CHIẾU bằng số học: a + b + cin = 2·cout + sum
//     (so cả 2 bit một lần, không cần bảng tay, không chép biểu thức XOR).
//  2. TASK kiem_mot_ca dùng chung → thêm phép thử không phải chép code.
//  3. Ba nguồn kích thích: vét cạn 8 tổ hợp, ngẫu nhiên 1.000 lần (seed cố
//     định → chạy lại ra y hệt), và kiểm "giữ ổn định" (đầu vào không đổi
//     thì đầu ra không đổi).
//  4. So bằng !== → bắt được cả x và z.
//  5. KIỂM CHÍNH TESTBENCH: chạy cùng lúc 1 mạch đúng + 4 mạch đột biến.
//     Mạch đúng phải PASS hết, mỗi đột biến phải bị bắt (FAIL ≥ 1).
// ============================================================

`timescale 1ns / 1ps
`default_nettype none

module tb_full_adder_tu_kiem;

    localparam SO_DUT = 5;                 // 0: mạch đúng, 1..4: đột biến

    reg  a, b, cin;
    wire [SO_DUT-1:0] sum, cout;

    // Cùng một bộ đầu vào đưa vào cả 5 mạch
    full_adder   d0 (.a(a), .b(b), .cin(cin), .sum(sum[0]), .cout(cout[0]));
    fa_dot_bien1 d1 (.a(a), .b(b), .cin(cin), .sum(sum[1]), .cout(cout[1]));
    fa_dot_bien2 d2 (.a(a), .b(b), .cin(cin), .sum(sum[2]), .cout(cout[2]));
    fa_dot_bien3 d3 (.a(a), .b(b), .cin(cin), .sum(sum[3]), .cout(cout[3]));
    fa_dot_bien4 d4 (.a(a), .b(b), .cin(cin), .sum(sum[4]), .cout(cout[4]));

    integer so_ca = 0;
    integer so_sai [0:SO_DUT-1];
    integer j, n, seed = 2026;
    integer tong;                          // giá trị đúng của a + b + cin (0..3)

    // Một phép thử: đặt đầu vào, chờ, so với tham chiếu cho cả 5 mạch
    task kiem_mot_ca;
        input A, B, CIN;
        input in_ra;
        begin
            a = A; b = B; cin = CIN;
            #10;
            tong = A + B + CIN;            // số học thường, độc lập với cổng logic
            so_ca = so_ca + 1;
            for (j = 0; j < SO_DUT; j = j + 1)
                if ({cout[j], sum[j]} !== tong[1:0]) so_sai[j] = so_sai[j] + 1;
            if (in_ra)
                $display("  %b+%b+%b = %0d | đúng: %b%b | đb1: %b%b đb2: %b%b đb3: %b%b đb4: %b%b",
                         A, B, CIN, tong, cout[0], sum[0], cout[1], sum[1],
                         cout[2], sum[2], cout[3], sum[3], cout[4], sum[4]);
        end
    endtask

    reg [1:0] truoc;
    integer i, ket_qua_tb;

    initial begin
        $dumpfile("song.vcd");
        $dumpvars(0, tb_full_adder_tu_kiem);
        for (j = 0; j < SO_DUT; j = j + 1) so_sai[j] = 0;

        $display("== 1. Vét cạn 8 tổ hợp (cột = {cout,sum} của từng mạch) ==");
        for (i = 0; i < 8; i = i + 1) kiem_mot_ca(i[2], i[1], i[0], 1);

        $dumpoff;
        $display("== 2. Ngẫu nhiên 1.000 lần (seed %0d) ==", seed);
        for (n = 0; n < 1000; n = n + 1)
            kiem_mot_ca($random(seed), $random(seed), $random(seed), 0);

        $display("== 3. Giữ ổn định: đầu vào đứng yên 100 ns, đầu ra không được đổi ==");
        kiem_mot_ca(1, 1, 0, 0);
        truoc = {cout[0], sum[0]};
        #100;
        so_ca = so_ca + 1;
        if ({cout[0], sum[0]} !== truoc) so_sai[0] = so_sai[0] + 1;

        $display("== Tổng kết (%0d phép thử) ==", so_ca);
        $display("  mạch đúng   : sai %0d lần -> %s", so_sai[0], so_sai[0] == 0 ? "PASS" : "FAIL");
        ket_qua_tb = (so_sai[0] == 0);
        for (j = 1; j < SO_DUT; j = j + 1) begin
            // chuỗi tiếng Việt có dấu phải nằm trong chuỗi định dạng, không đưa qua %s
            if (so_sai[j] > 0) $display("  đột biến %0d : sai %0d lần -> bị bắt (tốt)", j, so_sai[j]);
            else               $display("  đột biến %0d : sai %0d lần -> LỌT (testbench yếu!)", j, so_sai[j]);
            if (so_sai[j] == 0) ket_qua_tb = 0;
        end
        if (ket_qua_tb) $display("KẾT QUẢ: PASS — mạch đúng qua hết, testbench bắt được 4/4 đột biến");
        else            $display("KẾT QUẢ: FAIL");
        $finish;
    end

endmodule

`default_nettype wire
