// ============================================================
// tb_thanh_ghi8.v — Testbench tự kiểm tra cho Bài 5
// ============================================================
// Mạch tuần tự không vét cạn được (trạng thái phụ thuộc lịch sử), nên kiểm:
//  1. KỊCH BẢN (directed): reset → nạp → giữ khi en = 0 → d đổi giữa chu kỳ
//     → reset thắng en.
//  2. NGẪU NHIÊN có seed: 300 chu kỳ rst/en/d ngẫu nhiên, so với mô hình.
// Mô hình tham chiếu: biến q_md cập nhật đúng theo đề ở mỗi cạnh lên.
// Quy ước tránh "đua" (race): testbench đổi đầu vào ở CẠNH XUỐNG, đọc q sau
// cạnh lên 1 ns. Đầu vào không bao giờ đổi đúng lúc flip-flop lấy mẫu.
// ============================================================

`timescale 1ns / 1ps
`default_nettype none

module tb_thanh_ghi8;

    reg        clk = 0;
    reg        rst, en;
    reg  [7:0] d;
    wire [7:0] q;

    thanh_ghi8 dut (.clk(clk), .rst(rst), .en(en), .d(d), .q(q));

    always #5 clk = ~clk;          // chu kỳ 10 ns (100 MHz)

    reg  [7:0] q_md;               // mô hình tham chiếu
    integer so_sai = 0, so_ca = 0, n, seed = 2026;

    // Một chu kỳ: đặt đầu vào ở cạnh xuống, qua cạnh lên, cập nhật mô hình, so.
    task chu_ky;
        input r, e;
        input [7:0] dv;
        input in_ra;
        begin
            @(negedge clk);
            rst = r; en = e; d = dv;
            @(posedge clk);
            if (r)      q_md = 8'd0;
            else if (e) q_md = dv;
            #1;
            so_ca = so_ca + 1;
            if (q !== q_md) begin
                so_sai = so_sai + 1;
                $display("  FAIL t=%0d ns rst=%b en=%b d=%h: q=%h mong đợi %h", $time, r, e, dv, q, q_md);
            end else if (in_ra)
                $display("  t=%0d ns rst=%b en=%b d=%h -> q=%h  PASS", $time, r, e, dv, q);
        end
    endtask

    initial begin
        $dumpfile("song.vcd");
        $dumpvars(0, tb_thanh_ghi8);
        rst = 1; en = 0; d = 0; q_md = 8'hxx;

        $display("== 1. Kịch bản ==");
        chu_ky(1, 0, 8'h00, 1);   // reset
        chu_ky(0, 1, 8'hA5, 1);   // nạp A5
        chu_ky(0, 0, 8'h3C, 1);   // en = 0: d = 3C nhưng q giữ A5
        chu_ky(0, 0, 8'hFF, 1);   // vẫn giữ
        chu_ky(0, 1, 8'h3C, 1);   // nạp 3C

        // d nhấp nháy GIỮA chu kỳ: q không được đổi theo
        @(negedge clk); en = 1; d = 8'h11;
        #2 d = 8'h22; #2 d = 8'h33;          // vẫn trước cạnh lên (cạnh lên ở +5)
        @(posedge clk); q_md = 8'h33; #1;
        so_ca = so_ca + 1;
        if (q !== q_md) begin so_sai = so_sai + 1; $display("  FAIL nhấp nháy: q=%h", q); end
        else $display("  d đổi 11→22→33 giữa chu kỳ -> q=%h (chỉ giá trị tại cạnh lên)  PASS", q);

        chu_ky(1, 1, 8'h77, 1);   // rst = 1 và en = 1 cùng lúc: reset thắng → 00
        chu_ky(0, 1, 8'h77, 1);

        $display("== 2. Ngẫu nhiên 300 chu kỳ (seed %0d) ==", seed);
        for (n = 0; n < 300; n = n + 1)
            chu_ky(($random(seed) % 16) == 0,      // rst hiếm (~1/16)
                   $random(seed) & 1,
                   $random(seed), 0);

        if (so_sai == 0) $display("KẾT QUẢ: PASS %0d/%0d chu kỳ", so_ca, so_ca);
        else             $display("KẾT QUẢ: FAIL %0d/%0d chu kỳ", so_sai, so_ca);
        $finish;
    end

    // chỉ ghi sóng phần kịch bản cho dễ đọc
    initial begin #105; $dumpoff; end

endmodule

`default_nettype wire
