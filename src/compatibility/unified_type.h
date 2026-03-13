// 定义数据类型

#ifndef DATATYPE_H
#define DATATYPE_H

#include <stdint.h>
#include <stdlib.h>
#include "logging.hpp"


// 输入输出数据结构
typedef enum _tensor_layout
{
    NN_TENSOR_NCHW = 0,
    NN_TENSOR_NHWC = 1,
} tensor_layout_e;

// 数据类型枚举：int8, uint8, float32, float16
typedef enum _tensor_datatype
{
    NN_TENSOR_INT8 = 1,
    NN_TENSOR_UINT8 = 2,
    NN_TENSOR_FLOAT = 3,
    NN_TENSOR_FLOAT16 = 4,
} tensor_datatype_e;

// 数据的大小，维度
typedef struct
{
    uint32_t index;
    uint32_t n_dims;
    uint32_t dims[4];
    uint32_t n_elems;
    uint32_t size;
    tensor_datatype_e type;
    tensor_layout_e layout;
    int32_t zp;
    float scale;
} tensor_attr_s;


// 数据和数据信息
typedef struct
{
    tensor_attr_s attr;
    void *data;
} tensor_data_s;


// 将tensor类型转换为对应的字节大小
static size_t nn_tensor_type_to_size(tensor_datatype_e type)
{
    switch (type)
    {
    case NN_TENSOR_INT8:
        return sizeof(int8_t);
    case NN_TENSOR_UINT8:
        return sizeof(uint8_t);
    case NN_TENSOR_FLOAT:
        return sizeof(float);
    case NN_TENSOR_FLOAT16:
        return sizeof(uint16_t);
    default:
        NN_LOG_ERROR("unsupported tensor type");
        exit(-1);
    }
}



#endif // DATATYPE_H
