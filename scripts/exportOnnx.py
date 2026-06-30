'''
Author: wilbur
Version: 1.1
Date: 2026-06-27
Description: YOLOv8 ONNX 导出与 metadata 生成。
    读取 models/best.pt，校验已确认模型事实（task/imgSize/names/stride/forward shape），
    导出 ONNX（dynamic=True, nms=False, simplify=True, opset=12），
    校验 ONNX graph 与 onnxruntime 输出，计算模型 SHA256，写出 metadata json。
    1.1: imgsz 取值多来源回退。
'''

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

EXPECTED_TASK = 'detect'
EXPECTED_IMGSIZE = 640
EXPECTED_NAMES = {0: 'fullBody', 1: 'head', 2: 'upperBody'}
EXPECTED_STRIDE = [8, 16, 32]
EXPECTED_OUTPUT_SHAPE = (1, 7, 8400)
EXPECTED_INPUT_NAME = 'images'
EXPECTED_OUTPUT_NAME = 'output0'
EXPECTED_INPUT_LAYOUT = 'NCHW_RGB_FLOAT32_0_1'
EXPECTED_BOX_LAYOUT = 'cxcywh'

EXPORT_ARGS = {
    'imgsz': 640,
    'opset': 12,
    'dynamic': True,
    'simplify': True,
    'nms': False,
}


class ExportError(Exception):
    pass


def parseArgs():
    parser = argparse.ArgumentParser(description='Export YOLOv8 ONNX and metadata')
    parser.add_argument('--model', required=True, help='path to .pt model')
    parser.add_argument('--output', required=True, help='output ONNX path')
    parser.add_argument('--metadata', required=True, help='output metadata json path')
    parser.add_argument('--imgSize', type=int, required=True, help='model input size (must be 640)')
    parser.add_argument('--debug', action='store_true', help='verbose output')
    return parser.parse_args()


def debug(msg, enabled):
    if enabled:
        print('[DEBUG]', msg)


def info(msg):
    print('[INFO]', msg)


def fail(msg):
    print('[ERROR]', msg, file=sys.stderr)
    raise SystemExit(1)


def loadUltralyticsModel(modelPath, debugEnabled):
    from ultralytics import YOLO
    debug(f'loading model: {modelPath}', debugEnabled)
    return YOLO(modelPath)


def normalizeImgsz(value):
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    return [int(value)]


def readModelArg(source, key):
    if source is None:
        return None
    if isinstance(source, dict):
        return source.get(key)
    return getattr(source, key, None)


def validateModelFacts(model, imgSizeArg, debugEnabled):
    task = getattr(model, 'task', None)
    if task != EXPECTED_TASK:
        fail(f'model task mismatch: got {task!r}, expected {EXPECTED_TASK!r}')

    names = dict(getattr(model, 'names', {}))
    if names != EXPECTED_NAMES:
        fail(f'model names mismatch: got {names}, expected {EXPECTED_NAMES}')

    strideTensor = getattr(model, 'stride', None)
    if strideTensor is None:
        fail('model stride not found')
    stride = [int(s) for s in strideTensor.tolist()]
    if stride != EXPECTED_STRIDE:
        fail(f'model stride mismatch: got {stride}, expected {EXPECTED_STRIDE}')

    overrides = getattr(model, 'overrides', None) or {}
    modelImgsz = readModelArg(overrides, 'imgsz')
    imgszSource = 'overrides'
    if modelImgsz is None:
        ckpt = getattr(model, 'ckpt', None)
        trainArgs = readModelArg(ckpt, 'train_args')
        modelImgsz = readModelArg(trainArgs, 'imgsz')
        if modelImgsz is not None:
            imgszSource = 'ckpt.train_args'
    if modelImgsz is None:
        modelArgs = getattr(model, 'args', None)
        modelImgsz = readModelArg(modelArgs, 'imgsz')
        if modelImgsz is not None:
            imgszSource = 'model.args'
    if modelImgsz is None:
        fail('model imgsz not found in overrides/ckpt.train_args/model.args')
    modelImgszList = normalizeImgsz(modelImgsz)
    if any(v != EXPECTED_IMGSIZE for v in modelImgszList):
        fail(f'model imgsz mismatch: got {modelImgszList}, expected {EXPECTED_IMGSIZE}')

    if imgSizeArg != EXPECTED_IMGSIZE:
        fail(f'--imgSize mismatch: got {imgSizeArg}, expected {EXPECTED_IMGSIZE}')

    debug(f'imgsz source={imgszSource} value={modelImgszList}', debugEnabled)

    nn = model.model
    nn.eval()
    device = next(nn.parameters()).device
    with torch.no_grad():
        dummy = torch.zeros(1, 3, EXPECTED_IMGSIZE, EXPECTED_IMGSIZE, device=device)
        pred = nn(dummy)
    if isinstance(pred, (tuple, list)):
        predTensor = pred[0]
    else:
        predTensor = pred
    predShape = tuple(int(v) for v in predTensor.shape)
    if predShape != EXPECTED_OUTPUT_SHAPE:
        fail(f'forward output shape mismatch: got {predShape}, expected {EXPECTED_OUTPUT_SHAPE}')

    debug(f'task={task}', debugEnabled)
    debug(f'names={names}', debugEnabled)
    debug(f'stride={stride}', debugEnabled)
    debug(f'imgsz={modelImgszList}', debugEnabled)
    debug(f'forward shape={predShape}', debugEnabled)
    return {'task': task, 'names': names, 'stride': stride}


def exportOnnx(model, outputPath, debugEnabled):
    debug(f'export args: {EXPORT_ARGS}', debugEnabled)
    exported = model.export(
        format='onnx',
        imgsz=EXPORT_ARGS['imgsz'],
        dynamic=EXPORT_ARGS['dynamic'],
        nms=EXPORT_ARGS['nms'],
        simplify=EXPORT_ARGS['simplify'],
        opset=EXPORT_ARGS['opset'],
    )
    exportedPath = Path(str(exported))
    output = Path(outputPath).resolve()
    if exportedPath.resolve() != output:
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(exportedPath), str(output))
        debug(f'moved exported ONNX from {exportedPath} to {output}', debugEnabled)
    else:
        debug(f'exported ONNX at {output}', debugEnabled)
    return str(output)


def validateOnnxGraph(onnxPath, debugEnabled):
    model = onnx.load(onnxPath)
    onnx.checker.check_model(model)

    graph = model.graph
    if len(graph.input) != 1:
        fail(f'ONNX expects 1 input, got {len(graph.input)}')
    if len(graph.output) != 1:
        fail(f'ONNX expects 1 output, got {len(graph.output)}')

    inp = graph.input[0]
    if inp.name != EXPECTED_INPUT_NAME:
        fail(f'ONNX input name mismatch: got {inp.name!r}, expected {EXPECTED_INPUT_NAME!r}')
    inputDims = [d.dim_value if (d.dim_value > 0) else d.dim_param for d in inp.type.tensor_type.shape.dim]
    if len(inputDims) != 4:
        fail(f'ONNX input rank mismatch: got {inputDims}, expected 4 dims')
    if inputDims[1] != 3:
        fail(f'ONNX input channel mismatch: got {inputDims}, expected 3 channels')

    out = graph.output[0]
    if out.name != EXPECTED_OUTPUT_NAME:
        fail(f'ONNX output name mismatch: got {out.name!r}, expected {EXPECTED_OUTPUT_NAME!r}')
    outputDims = [d.dim_value if (d.dim_value > 0) else d.dim_param for d in out.type.tensor_type.shape.dim]
    if len(outputDims) != 3:
        fail(f'ONNX output rank mismatch: got {outputDims}, expected rank 3')
    if outputDims[1] != 7:
        fail(f'ONNX output channel mismatch: got {outputDims}, expected 7 (4 box + 3 classes)')

    for node in graph.node:
        if node.op_type == 'NonMaxSuppression':
            fail('ONNX graph contains NonMaxSuppression node; expected NMS-free export')

    debug(f'ONNX input={inp.name} dims={inputDims}', debugEnabled)
    debug(f'ONNX output={out.name} dims={outputDims}', debugEnabled)
    return inputDims, outputDims


def validateOnnxRuntime(onnxPath, debugEnabled):
    sess = ort.InferenceSession(onnxPath, providers=['CPUExecutionProvider'])
    inputName = sess.get_inputs()[0].name
    feed = {inputName: np.zeros((1, 3, EXPECTED_IMGSIZE, EXPECTED_IMGSIZE), dtype=np.float32)}
    outputs = sess.run(None, feed)
    out = outputs[0]
    shape = tuple(int(v) for v in out.shape)
    if shape != EXPECTED_OUTPUT_SHAPE:
        fail(f'onnxruntime output shape mismatch: got {shape}, expected {EXPECTED_OUTPUT_SHAPE}')
    if np.isnan(out).any():
        fail('onnxruntime output contains NaN')
    if np.isinf(out).any():
        fail('onnxruntime output contains Inf')
    debug(f'onnxruntime output shape={shape} min={out.min():.6f} max={out.max():.6f}', debugEnabled)


def computeSha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def writeMetadata(metadataPath, fields, debugEnabled):
    Path(metadataPath).parent.mkdir(parents=True, exist_ok=True)
    with open(metadataPath, 'w', encoding='utf-8') as f:
        json.dump(fields, f, indent=2, ensure_ascii=False)
        f.write('\n')
    debug(f'metadata written to {metadataPath}', debugEnabled)


def main():
    args = parseArgs()
    if args.imgSize != EXPECTED_IMGSIZE:
        fail(f'--imgSize must be {EXPECTED_IMGSIZE}')

    debug(f'python={sys.version}', args.debug)
    if args.debug:
        import ultralytics
        import onnx as _onnx
        print('[DEBUG]', 'ultralytics', ultralytics.__version__)
        print('[DEBUG]', 'torch', torch.__version__)
        print('[DEBUG]', 'onnx', _onnx.__version__)
        print('[DEBUG]', 'onnxruntime', ort.__version__)

    model = loadUltralyticsModel(args.model, args.debug)
    facts = validateModelFacts(model, args.imgSize, args.debug)

    onnxPath = exportOnnx(model, args.output, args.debug)
    validateOnnxGraph(onnxPath, args.debug)
    validateOnnxRuntime(onnxPath, args.debug)

    sha = computeSha256(args.model)
    expectedSha = 'bc686d5ef4528553f8ae8dd10b53e89cb56f6bdbddd02bd1c1b61325a93ad4c3'
    if sha != expectedSha:
        fail(f'model sha256 mismatch: got {sha}, expected {expectedSha}')

    classNames = [facts['names'][i] for i in sorted(facts['names'].keys())]
    metadataFields = {
        'modelPath': args.model,
        'onnxPath': args.output,
        'modelSha256': sha,
        'task': facts['task'],
        'inputWidth': EXPECTED_IMGSIZE,
        'inputHeight': EXPECTED_IMGSIZE,
        'inputName': EXPECTED_INPUT_NAME,
        'inputLayout': EXPECTED_INPUT_LAYOUT,
        'outputName': EXPECTED_OUTPUT_NAME,
        'outputShapeFor640': list(EXPECTED_OUTPUT_SHAPE),
        'boxLayout': EXPECTED_BOX_LAYOUT,
        'classCount': len(classNames),
        'classNames': classNames,
        'stride': facts['stride'],
        'exportArgs': dict(EXPORT_ARGS),
    }
    writeMetadata(args.metadata, metadataFields, args.debug)

    info('ONNX export and metadata generation succeeded')
    info(f'onnx={onnxPath} metadata={args.metadata}')


if __name__ == '__main__':
    main()
