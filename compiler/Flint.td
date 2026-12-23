// The logical graph is SSA over static, batch-one CHW activations.
// All quantizers operate on signed byte codes.
include "mlir/IR/OpBase.td"

def Flint : Dialect {
  let name = "flint";
  let cppNamespace = "::flint";
}
def FlintISA : Dialect {
  let name = "flint_isa";
  let cppNamespace = "::flint::device";
}

def CHW : RankedTensorOf<[I8], [HasAnyRankOfPred<[3]>, HasStaticShapePred]>;
def Bytes : SignlessIntElementsAttr<8>;
class Layer<string name, dag args> : Op<Flint, name> {
  let arguments = !con((ins StrAttr:$tensor), args);
  let results = (outs CHW:$result);
  let hasVerifier = 1;
}
def InputOp : Layer<"input", (ins)>;
def ConvOp : Layer<"conv_i8", (ins CHW:$input, Bytes:$weights,
    I32ElementsAttr:$bias, DenseI64ArrayAttr:$pads, I64Attr:$stride,
    I64Attr:$xZero, I64Attr:$wZero, I64Attr:$yZero, F32Attr:$scale,
    OptionalAttr<Bytes>:$silu)>;
def SiluOp : Layer<"silu", (ins CHW:$input, Bytes:$table)>;
def MapOp : Layer<"map", (ins CHW:$input, Bytes:$table)>;
def AddOp : Layer<"add", (ins CHW:$skip, CHW:$input, Bytes:$table, F64Attr:$ratio)>;
def PoolOp : Layer<"maxpool", (ins CHW:$input)>;
def ResizeOp : Layer<"resize", (ins CHW:$input)>;
def ConcatOp : Layer<"concat", (ins Variadic<CHW>:$inputs)>;
def OutputOp : Op<Flint, "output"> {
  let arguments = (ins Variadic<CHW>:$heads);
}

// The physical dialect is an ordered, side-effecting command stream.
// Addresses and parameter offsets are in bytes, including the SRAM tag.
def ProgramOp : Op<FlintISA, "program"> {
  let arguments = (ins I64Attr:$sram, I64Attr:$ddr, I64Attr:$resident,
                       DenseI64ArrayAttr:$io, Bytes:$constants);
}
class Instruction<string name, dag extra> : Op<FlintISA, name> {
  let arguments = !con((ins I64Attr:$src, I64Attr:$dst, DenseI64ArrayAttr:$shape,
                            StrAttr:$origin), extra);
}
def LoadOp : Instruction<"load", (ins I64Attr:$srcPitch)>;
def StoreOp : Instruction<"store", (ins I64Attr:$dstPitch)>;
def CopyOp : Instruction<"copy", (ins I64Attr:$srcPitch, I64Attr:$dstPitch)>;
def ConvolveOp : Instruction<"conv", (ins DenseI64ArrayAttr:$outputShape,
    I64Attr:$kernel, I64Attr:$stride, I64Attr:$left, I64Attr:$top, I64Attr:$params,
    I64Attr:$srcPitch, I64Attr:$dstPitch)>;
def LookupOp : Instruction<"map", (ins I64Attr:$params)>;
def ResidualOp : Instruction<"add", (ins I64Attr:$rhs, I64Attr:$params)>;
def MaxPoolOp : Instruction<"maxpool", (ins)>;
def UpsampleOp : Instruction<"resize", (ins)>;
