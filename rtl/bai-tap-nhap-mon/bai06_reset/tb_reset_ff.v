// ============================================================
// tb_reset_ff.v — Testbench tự kiểm tra cho Bài 6
// ============================================================
// Cùng clk, d, rst đưa vào CẢ HAI thanh ghi, kiểm theo THỜI ĐIỂM:
//  1. rst lên giữa chu kỳ (không trùng cạnh clk):
//       ngay sau 1 ns : q_async = 0, q_sync vẫn giữ giá trị cũ
//       sau cạnh lên  : cả hai = 0
//  2. Nhả rst: cả hai nạp lại d ở cạnh lên đầu tiên sau đó.
//  3. Xung rst NGẮN (3 ns) lọt giữa hai cạnh lên:
//       q_async về 0 rồi nạp lại ở cạnh sau; q_sync không hề biết có reset.
// Mỗi kiểm tra in ra mong đợi viết tay theo đề.
// ============================================================

`timescale 1ns / 1ps
`default_nettype none

module tb_reset_ff;

    reg        clk = 0, rst = 0;
    reg  [3:0] d = 0;
    wire [3:0] q_sync, q_async;

    ff_sync  u_s (.clk(clk), .rst(rst), .d(d), .q(q_sync));
    ff_async u_a (.clk(clk), .rst(rst), .d(d), .q(q_async));

    always #5 clk = ~clk;      // cạnh lên tại 5, 15, 25, ... ns

    integer so_sai = 0, so_ca = 0;

    task kiem;
        input [3:0] md_s, md_a;
        begin
            so_ca = so_ca + 1;
            if (q_sync === md_s && q_async === md_a)
                $display(" -> q_sync=%0d q_async=%0d  PASS", q_sync, q_async);
            else begin
                so_sai = so_sai + 1;
                $display(" -> q_sync=%0d q_async=%0d | mong đợi %0d %0d  FAIL",
                         q_sync, q_async, md_s, md_a);
            end
        end
    endtask

    initial begin
        $dumpfile("song.vcd");
        $dumpvars(0, tb_reset_ff);

        // Khởi động: reset cả hai cho sạch rồi nạp 9
        rst = 1; #12; rst = 0; d = 4'd9;
        @(posedge clk); #1;                                  // t = 16
        begin $write("  t=%0d ns, nạp 9", $time); kiem(9, 9); end

        $display("== 1. rst lên giữa chu kỳ ==");
        #6 rst = 1;                                          // t = 22, cạnh lên kế ở 25
        #1 begin $write("  t=%0d ns, 1 ns sau khi rst lên", $time); kiem(9, 0); end               // t = 23
        @(posedge clk); #1;                                  // t = 26
        begin $write("  t=%0d ns, sau cạnh lên kế tiếp", $time); kiem(0, 0); end

        $display("== 2. Nhả rst ==");
        #6 rst = 0; d = 4'd6;                                // t = 32
        #1 begin $write("  t=%0d ns, vừa nhả, chưa có cạnh", $time); kiem(0, 0); end              // t = 33
        @(posedge clk); #1;                                  // t = 36
        begin $write("  t=%0d ns, cạnh lên đầu tiên sau nhả", $time); kiem(6, 6); end

        $display("== 3. Xung rst ngắn 3 ns giữa hai cạnh ==");
        #2 rst = 1;                                          // t = 38
        #1 begin $write("  t=%0d ns, trong xung", $time); kiem(6, 0); end                         // t = 39
        #2 rst = 0;                                          // t = 41 (xung 38–41, cạnh ở 35 và 45)
        #1 begin $write("  t=%0d ns, xung vừa hết", $time); kiem(6, 0); end                       // t = 42
        @(posedge clk); #1;                                  // t = 46
        begin $write("  t=%0d ns, cạnh lên sau xung", $time); kiem(6, 6); end

        if (so_sai == 0) $display("KẾT QUẢ: PASS %0d/%0d kiểm tra", so_ca, so_ca);
        else             $display("KẾT QUẢ: FAIL %0d/%0d kiểm tra", so_sai, so_ca);
        #10 $finish;
    end

endmodule

`default_nettype wire
