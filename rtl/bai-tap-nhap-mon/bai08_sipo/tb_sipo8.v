// ============================================================
// tb_sipo8.v — Testbench tự kiểm tra cho Bài 8
// ============================================================
// Testbench đóng vai "bên gửi": tách byte thành 8 bit, gửi bit cao trước.
// Đáp án là chính byte đã gửi (không cần mô hình dịch bit).
//  1. 4 byte mẫu dễ đọc: A5, 3C, FF, 00 (gửi liền, không nghỉ).
//  2. Gửi byte 96 có CHÈN chu kỳ en = 0 giữa chừng: thanh ghi phải đứng yên.
//  3. 50 byte ngẫu nhiên, nghỉ ngẫu nhiên giữa các bit.
// Kiểm thêm: valid chỉ bật 1 chu kỳ, đúng sau bit thứ 8, không bật sai lúc khác.
// ============================================================

`timescale 1ns / 1ps
`default_nettype none

module tb_sipo8;

    reg        clk = 0, rst = 1, en = 0, sin = 0;
    wire [7:0] q;
    wire       valid;

    sipo8 dut (.clk(clk), .rst(rst), .en(en), .sin(sin), .q(q), .valid(valid));
    always #5 clk = ~clk;

    integer so_sai = 0, so_byte = 0, so_valid = 0, k, n, seed = 7;
    reg [7:0] da_gui [0:63];   // danh sách byte đã gửi, theo thứ tự

    // gửi 1 bit (đổi ở cạnh xuống), có thể nghỉ trước đó vài chu kỳ
    task gui_bit;
        input b;
        input integer nghi;
        integer j;
        begin
            for (j = 0; j < nghi; j = j + 1) begin
                @(negedge clk); en = 0; sin = $random(seed);   // sin rác khi en = 0
            end
            @(negedge clk); en = 1; sin = b;
        end
    endtask

    task gui_byte;
        input [7:0] B;
        input integer kieu_nghi;   // 0: liền, 1: nghỉ ở bit 4, 2: nghỉ ngẫu nhiên
        begin
            da_gui[so_byte] = B;
            for (k = 7; k >= 0; k = k - 1)
                gui_bit(B[k], kieu_nghi == 0 ? 0 :
                              kieu_nghi == 1 ? (k == 3 ? 3 : 0) :
                              ($random(seed) & 3));
            so_byte = so_byte + 1;
        end
    endtask

    // Bộ kiểm chạy song song: mỗi lần valid = 1, q phải bằng byte vừa gửi
    always @(posedge clk) begin
        #1;
        if (valid === 1'b1) begin
            if (q !== da_gui[so_valid]) begin
                so_sai = so_sai + 1;
                $display("  FAIL byte %0d: q=%h mong đợi %h", so_valid + 1, q, da_gui[so_valid]);
            end else if (so_valid < 5)
                $display("  byte %0d: gửi %h (%b) -> q=%h  PASS", so_valid + 1, da_gui[so_valid], da_gui[so_valid], q);
            so_valid = so_valid + 1;
        end
    end

    initial begin
        $dumpfile("song.vcd");
        $dumpvars(0, tb_sipo8);
        @(negedge clk); @(negedge clk); rst = 0;

        $display("== 1. Byte mẫu, gửi liền ==");
        gui_byte(8'hA5, 0); gui_byte(8'h3C, 0); gui_byte(8'hFF, 0); gui_byte(8'h00, 0);
        @(negedge clk); en = 0; @(negedge clk);     // chờ byte cuối được kiểm rồi mới in tiêu đề mục sau
        $display("== 2. Byte 96, nghỉ 3 chu kỳ giữa bit 4 và bit 3 ==");
        gui_byte(8'h96, 1);
        @(negedge clk); en = 0;
        @(negedge clk); $dumpoff;
        $display("== 3. 50 byte ngẫu nhiên, nghỉ ngẫu nhiên ==");
        for (n = 0; n < 50; n = n + 1) gui_byte($random(seed), 2);
        @(negedge clk); en = 0;
        repeat (3) @(negedge clk);

        // valid phải bật đúng 1 lần cho mỗi byte (không thừa, không thiếu)
        if (so_valid != so_byte) begin
            so_sai = so_sai + 1;
            $display("  FAIL: gửi %0d byte nhưng valid bật %0d lần", so_byte, so_valid);
        end
        if (so_sai == 0) $display("KẾT QUẢ: PASS %0d/%0d byte, valid bật đúng %0d lần", so_byte, so_byte, so_valid);
        else             $display("KẾT QUẢ: FAIL %0d lỗi", so_sai);
        $finish;
    end

endmodule

`default_nettype wire
