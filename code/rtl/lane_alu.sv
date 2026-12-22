// A 4-lane integer ALU that honors an execution mask, plus a round-robin
// arbiter that picks one ready warp out of four. Small enough to read in one go.
module warp_arbiter (
    input  logic       clk, rst,
    input  logic [3:0] ready,      // which warps could issue this cycle
    output logic [3:0] grant       // one-hot: the warp that does issue
);
    logic [3:0] last;              // one-hot: who went last time
    logic [3:0] after;             // warps with a higher number than `last`
    logic [3:0] candidates;
    assign after      = ~(last | (last - 4'd1));
    assign candidates = |(ready & after) ? (ready & after) : ready;
    assign grant      = candidates & (~candidates + 4'd1);   // lowest set bit
    always_ff @(posedge clk)
        if (rst)        last <= 4'b1000;
        else if (|grant) last <= grant;
endmodule

module lane_alu #(parameter W = 16, LANES = 4) (
    input  logic                 clk,
    input  logic [LANES-1:0]     mask,        // execution mask, one bit per lane
    input  logic [1:0]           op,          // 0 add, 1 sub, 2 and, 3 less-than
    input  logic [LANES*W-1:0]   a, b, old,   // `old` = destination's current value
    output logic [LANES*W-1:0]   result
);
    for (genvar i = 0; i < LANES; i++) begin : lane
        logic [W-1:0] x, y, r;
        assign x = a[i*W +: W];
        assign y = b[i*W +: W];
        always_comb
            case (op)
                2'd0: r = x + y;
                2'd1: r = x - y;
                2'd2: r = x & y;
                2'd3: r = {{(W-1){1'b0}}, x < y};
            endcase
        // A masked-off lane keeps its old register value.
        always_ff @(posedge clk)
            result[i*W +: W] <= mask[i] ? r : old[i*W +: W];
    end
endmodule
