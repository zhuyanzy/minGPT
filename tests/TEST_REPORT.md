# minGPT 测试报告

## 测试环境

- **测试框架**: pytest (必须), unittest (可选)
- **Mock工具**: unittest.mock (用于模拟模型下载和权重加载)
- **Python版本**: Python 3.x with PyTorch

## 测试文件结构

```
tests/
├── conftest.py              # pytest fixtures 和 mock 配置
├── test_units.py            # 单元测试
├── test_integration.py      # 集成测试
├── test_model_specific.py   # 模型特定测试
├── test_strict.py           # 严格数学验证测试
└── run_tests.py              # 测试运行脚本
```

---

## 单元测试 (test_units.py)

### 1. TestTokenizer - Tokenizer 正确性测试

| 测试用例 | 描述 | 预期结果 |
|---------|------|---------|
| test_encoder_basic_functionality | 测试编码器基本功能 | 返回非空列表 |
| test_encoder_returns_list_of_integers | 测试返回整数列表 | 所有元素为整数 |
| test_decoder_functionality | 测试解码器功能 | 返回字符串 |
| test_encoder_decode_consistency | 测试编解码一致性 | 输出为字符串 |
| test_bpe_tokenizer_call | 测试 BPETokenizer __call__ 方法 | 返回 PyTorch Tensor |
| test_bpe_tokenizer_output_shape | 测试输出形状 | 形状为 (1, seq_len) |
| test_bpe_tokenizer_decode | 测试解码方法 | 返回字符串 |

### 2. TestModelArchitecture - 模型架构测试

| 测试用例 | 描述 | 预期结果 |
|---------|------|---------|
| test_gpt_initialization | 测试 GPT 模型初始化 | 模型非空 |
| test_gpt_forward_returns_logits_and_loss | 测试前向返回 logits 和 loss | 两者非空 |
| test_gpt_forward_output_shape | 测试输出形状 | (batch, seq, vocab) |
| test_gpt_forward_with_targets_returns_loss | 测试有目标返回损失 | 损失为正数 |
| test_gpt_forward_without_targets_no_loss | 测试无目标不计算损失 | loss = None |
| test_gpt_config_block_size | 测试 block_size 配置 | 匹配配置值 |
| test_gpt_vocab_size | 测试词汇表大小 | 匹配配置值 |
| test_gpt_has_transformer_layers | 测试 transformer 层存在 | 有 h 属性 |
| test_gpt_has_lm_head | 测试语言模型头 | 有 lm_head 线性层 |
| test_gpt_sequence_length_limit | 测试序列长度限制 | 超过长度时抛出异常 |

### 3. TestLossFunction - 损失函数测试

| 测试用例 | 描述 | 预期结果 |
|---------|------|---------|
| test_cross_entropy_loss_computation | 测试交叉熵损失计算 | 损失 > 0 |
| test_loss_is_scalar | 测试损失是标量 | ndim = 0 |
| test_loss_backward_propagation | 测试损失反向传播 | 所有参数有梯度 |
| test_loss_reproducibility | 测试损失计算可重复性 | 相同输入损失相同 |
| test_different_inputs_different_losses | 测试不同输入不同损失 | 损失值不同 |
| test_loss_nan_inf_detection | 测试损失值有效性 | 非 NaN/Inf |

### 4. TestNewGELU - 激活函数测试

| 测试用例 | 描述 | 预期结果 |
|---------|------|---------|
| test_new_gelu_forward | 测试前向传播 | 输出形状正确 |
| test_new_gelu_output_range | 测试输出范围 | 在合理范围内 |

### 5. TestCausalSelfAttention - 因果自注意力测试

| 测试用例 | 描述 | 预期结果 |
|---------|------|---------|
| test_attention_output_shape | 测试输出形状 | 与输入形状相同 |
| test_attention_causality | 测试因果性质 | 无 NaN/Inf |

### 6. TestBlock - Transformer Block 测试

| 测试用例 | 描述 | 预期结果 |
|---------|------|---------|
| test_block_output_shape | 测试输出形状 | 与输入形状相同 |
| test_block_residual_connections | 测试残差连接 | 无 NaN |

### 7. TestModelUtils - 模型工具测试

| 测试用例 | 描述 | 预期结果 |
|---------|------|---------|
| test_config_merge_from_dict | 测试配置字典合并 | 合并正确 |
| test_config_to_dict | 测试配置转字典 | 转换正确 |
| test_config_str_representation | 测试配置字符串表示 | 包含值 |

### 8. TestConfigureOptimizers - 优化器配置测试

| 测试用例 | 描述 | 预期结果 |
|---------|------|---------|
| test_configure_optimizers_returns_optimizer | 测试返回优化器 | 返回 AdamW |
| test_optimizer_has_correct_parameters | 测试参数分组 | 2个分组 |
| test_optimizer_lr_setting | 测试学习率设置 | 正确设置 |

### 9. TestGenerate - 文本生成测试

| 测试用例 | 描述 | 预期结果 |
|---------|------|---------|
| test_generate_returns_tensor | 测试生成返回张量 | 形状正确 |
| test_generate_with_temperature | 测试温度参数 | 生成成功 |
| test_generate_with_top_k | 测试 top_k 参数 | 生成成功 |

### 10. TestModelParameters - 模型参数测试

| 测试用例 | 描述 | 预期结果 |
|---------|------|---------|
| test_model_has_trainable_parameters | 测试可训练参数 | > 0 个 |
| test_model_total_parameters | 测试总参数数 | > 0 |
| test_embedding_parameters | 测试嵌入层参数 | 维度正确 |

---

## 集成测试 (test_integration.py)

### 1. TestTrainingLoop - 训练循环测试

| 测试用例 | 描述 | 预期结果 |
|---------|------|---------|
| test_single_training_step | 测试单步训练 | 损失 > 0 |
| test_training_loss_decreases | 测试训练损失 | 损失下降趋势 |
| test_training_updates_parameters | 测试参数更新 | 参数改变 |
| test_training_with_gradient_clipping | 测试梯度裁剪 | 完成训练 |
| test_optimizer_step_occurs | 测试优化器步骤 | 优化器非空 |
| test_training_on_cpu | 测试 CPU 训练 | 设备正确 |
| test_training_batch_size | 测试批次大小 | 配置正确 |

### 2. TestInferencePipeline - 推理管道测试

| 测试用例 | 描述 | 预期结果 |
|---------|------|---------|
| test_inference_from_raw_input | 测试原始输入推理 | 输出形状正确 |
| test_inference_to_label_output | 测试标签输出 | 标签在范围内 |
| test_inference_batch_processing | 测试批量推理 | 批次处理正确 |
| test_inference_reproducibility | 测试推理可重复 | 结果一致 |
| test_inference_with_different_sequence_lengths | 测试不同序列长度 | 长度正确 |
| test_full_generation_pipeline | 测试完整生成管道 | 输出增长 |
| test_generation_with_sampling | 测试带采样生成 | 采样成功 |
| test_generation_deterministic_without_sampling | 测试确定性生成 | 结果可重复 |

### 3. TestEndToEndPipeline - 端到端测试

| 测试用例 | 描述 | 预期结果 |
|---------|------|---------|
| test_text_to_text_pipeline | 测试文本到文本管道 | 完整流程 |
| test_train_then_infer_pipeline | 测试训练后推理 | 管道正常 |
| test_model_state_consistency | 测试模型状态一致性 | 状态切换正常 |
| test_batch_inference_consistency | 测试批量推理一致性 | 结果一致 |

### 4. TestTrainingWithCallbacks - 训练回调测试

| 测试用例 | 描述 | 预期结果 |
|---------|------|---------|
| test_callback_is_called | 测试回调被调用 | 调用次数正确 |
| test_multiple_callbacks | 测试多个回调 | 全部调用 |

### 5. TestModelDeviceHandling - 设备处理测试

| 测试用例 | 描述 | 预期结果 |
|---------|------|---------|
| test_model_cpu_inference | 测试 CPU 推理 | 设备正确 |

---

## 模型特定测试 (test_model_specific.py)

### 1. TestGradientCheck - 梯度检查测试

| 测试用例 | 描述 | 预期结果 |
|---------|------|---------|
| test_all_parameters_have_gradients | 测试所有参数有梯度 | 全部有梯度 |
| test_gradients_are_not_zero | 测试梯度非零 | 存在非零梯度 |
| test_gradient_flow_through_attention | 测试梯度流经注意力 | 梯度存在 |
| test_gradient_flow_through_embeddings | 测试梯度流经嵌入 | 梯度存在 |
| test_gradient_flow_through_lm_head | 测试梯度流经 LM head | 梯度存在 |
| test_parameters_are_updatable | 测试参数可更新 | 参数改变 |
| test_gradient_norm_is_finite | 测试梯度范数有限 | 非 NaN/Inf |
| test_gradient_clipping_effect | 测试梯度裁剪效果 | 范数受限 |
| test_no_gradient_in_eval_mode | 测试评估模式无梯度 | requires_grad=False |

### 2. TestWeightSaveLoad - 权重保存加载测试

| 测试用例 | 描述 | 预期结果 |
|---------|------|---------|
| test_save_load_state_dict | 测试保存加载状态字典 | 加载成功 |
| test_loaded_model_produces_same_output | 测试加载模型输出一致 | 输出匹配 |
| test_save_load_with_different_vocab_size | 测试不同词汇表大小 | 加载成功 |
| test_partial_state_dict_loading | 测试部分状态加载 | 可部分加载 |
| test_state_dict_keys_consistency | 测试键一致性 | 键匹配 |
| test_save_load_preserves_gradients | 测试保存后无梯度 | 梯度清除 |
| test_checkpoint_saving | 测试检查点保存 | 保存完整 |
| test_model_serialization_format | 测试模型序列化 | 序列化成功 |

### 3. TestPretrainedWeights - 预训练权重测试

| 测试用例 | 描述 | 预期结果 |
|---------|------|---------|
| test_from_pretrained_mock | 测试预训练加载模拟 | 模拟成功 |
| test_pretrained_config_validation | 测试配置验证 | 验证通过 |

### 4. TestModelInitialization - 模型初始化测试

| 测试用例 | 描述 | 预期结果 |
|---------|------|---------|
| test_weight_initialization | 测试权重初始化 | 权重非零 |
| test_bias_initialization | 测试偏置初始化 | 偏置为零 |
| test_layer_norm_initialization | 测试 LayerNorm 初始化 | weight=1, bias=0 |

### 5. TestModelConfigurations - 模型配置测试

| 测试用例 | 描述 | 预期结果 |
|---------|------|---------|
| test_different_model_types | 测试不同模型类型 | 初始化成功 |
| test_custom_layer_head_embd_config | 测试自定义配置 | 配置正确 |
| test_invalid_config_raises_error | 测试无效配置 | 抛出异常 |
| test_both_model_type_and_params_raises_error | 测试重复配置 | 抛出异常 |

### 6. TestDropout - Dropout 测试

| 测试用例 | 描述 | 预期结果 |
|---------|------|---------|
| test_dropout_disabled_in_eval | 测试评估模式 dropout 禁用 | 输出确定 |
| test_dropout_enabled_in_train | 测试训练模式 dropout 启用 | 输出随机 |

### 7. TestMemoryEfficiency - 内存效率测试

| 测试用例 | 描述 | 预期结果 |
|---------|------|---------|
| test_model_memory_footprint | 测试模型内存占用 | 参数数合理 |
| test_forward_pass_memory | 测试前向传播内存 | 输出正确 |

---

## 运行测试

### 安装依赖

```bash
pip install pytest pytest-html pytest-cov torch
```

### 运行所有测试

```bash
cd minGPT
python -m pytest tests/ -v --html=test_report.html --self-contained-html
```

### 运行特定测试文件

```bash
# 单元测试
python -m pytest tests/test_units.py -v

# 集成测试
python -m pytest tests/test_integration.py -v

# 模型特定测试
python -m pytest tests/test_model_specific.py -v
```

### 运行特定测试类

```bash
python -m pytest tests/test_units.py::TestTokenizer -v
python -m pytest tests/test_units.py::TestModelArchitecture -v
python -m pytest tests/test_integration.py::TestTrainingLoop -v
python -m pytest tests/test_model_specific.py::TestGradientCheck -v
```

---

## 测试覆盖率

- **单元测试**: 覆盖 Tokenizer、模型架构、损失函数、激活函数等
- **集成测试**: 覆盖训练循环、推理管道、端到端流程
- **模型特定测试**: 覆盖梯度检查、权重保存加载、模型配置

---

## Mock 使用说明

测试中使用 `unittest.mock` 来模拟以下组件:

1. **BPE Encoder/Decoder**: 模拟 `mingpt.bpe.get_encoder` 返回的 encoder
2. **预训练模型加载**: 模拟 `transformers.GPT2LMHeadModel.from_pretrained`
3. **数据集**: 使用内存中的简单数据集

这些 Mock 确保测试不需要真正下载模型或访问外部资源。

---

## 测试报告示例输出

```
========================= test session starts ==========================
collected 150 items

tests/test_units.py::TestTokenizer::test_encoder_basic_functionality PASSED
tests/test_units.py::TestTokenizer::test_encoder_returns_list_of_integers PASSED
...
tests/test_integration.py::TestTrainingLoop::test_single_training_step PASSED
...
tests/test_model_specific.py::TestGradientCheck::test_all_parameters_have_gradients PASSED
...

=========================== 150 passed in 45.23s ===========================
```

---

## 严格数学验证测试 (test_strict.py)

### 1. TestLossFunctionStrict - 严格损失函数验证

| 测试用例 | 描述 | 严格断言 |
|---------|------|---------|
| test_cross_entropy_matches_manual_calculation | 验证模型损失与手动计算完全匹配 | `torch.allclose(atol=1e-6)` |
| test_loss_value_range_for_known_distribution | 验证已知分布的损失值在理论范围内 | 损失 < log(vocab_size) * 2 |
| test_loss_decreases_with_correct_targets | 验证正确目标比随机目标损失更低 | `correct_loss <= random_loss` |
| test_loss_gradient_magnitude | 验证损失梯度幅值在合理范围 | `1e-10 < grad_norm < 1e6` |
| test_loss_batch_size_invariance | 验证损失对批次大小的不变性 | `torch.allclose(atol=1e-5)` |
| test_loss_ignore_index_effect | 验证 ignore_index 正确忽略特定目标 | 损失值不同 |

### 2. TestAttentionMechanismStrict - 严格注意力机制验证

| 测试用例 | 描述 | 严格断言 |
|---------|------|---------|
| test_attention_weights_sum_to_one | 验证注意力权重和为1 | `torch.allclose(atol=1e-5)` |
| test_causal_mask_prevents_future_attention | 验证因果掩码阻止未来关注 | `== float('-inf')` |
| test_attention_output_dimension | 验证输出维度精确匹配 | 形状完全匹配 |
| test_attention_head_split_correctness | 验证多头分割正确性 | QKV 形状精确匹配 |

### 3. TestNewGELUStrict - 严格 GELU 验证

| 测试用例 | 描述 | 严格断言 |
|---------|------|---------|
| test_gelu_approximation_accuracy | 验证 GELU 近似精度 | 误差 < 0.02 |
| test_gelu_monotonicity | 验证 GELU 单调性 | `diff >= -1e-6` |
| test_gelu_symmetry_properties | 验证 GELU 对称性质 | 正输入正输出，负输入负输出 |
| test_gelu_boundary_behavior | 验证 GELU 边界行为 | 大正数≈输入，大负数≈0 |

### 4. TestEmbeddingStrict - 严格嵌入层验证

| 测试用例 | 描述 | 严格断言 |
|---------|------|---------|
| test_token_embedding_lookup_correctness | 验证 token 嵌入查找正确性 | `torch.allclose` |
| test_position_embedding_range | 验证位置嵌入范围 | `0.01 < std < 1.0` |
| test_embedding_gradient_flow | 验证嵌入层梯度流 | 梯度范数 > 0 |

### 5. TestLayerNormStrict - 严格 LayerNorm 验证

| 测试用例 | 描述 | 严格断言 |
|---------|------|---------|
| test_layer_norm_statistics | 验证输出统计特性 | 均值≈0, 方差≈1 |
| test_layer_norm_affine_parameters | 验证仿射参数 | weight=1, bias=0 |

### 6. TestForwardPassStrict - 严格前向传播验证

| 测试用例 | 描述 | 严格断言 |
|---------|------|---------|
| test_logits_probability_distribution | 验证 logits 可转换为有效概率 | 概率和=1, 概率∈[0,1] |
| test_output_determinism_with_seed | 验证固定种子输出确定性 | `torch.equal` |
| test_residual_connection_preservation | 验证残差连接保留信息 | 形状匹配，值不同 |
| test_sequence_length_independence | 验证不同序列长度独立处理 | 形状精确匹配 |

### 7. TestGradientNumericsStrict - 严格梯度数值验证

| 测试用例 | 描述 | 严格断言 |
|---------|------|---------|
| test_gradient_numerical_stability | 验证梯度数值稳定性 | 无 NaN/Inf |
| test_gradient_direction_consistency | 验证梯度方向一致性 | `torch.equal` |
| test_gradient_scale_with_loss_scale | 验证梯度与损失缩放关系 | 比例≈2.0 |

### 8. TestWeightInitializationStrict - 严格权重初始化验证

| 测试用例 | 描述 | 严格断言 |
|---------|------|---------|
| test_weight_distribution_statistics | 验证权重分布统计 | `|mean| < 0.1`, `0.01 < std < 0.1` |
| test_residual_projection_initialization | 验证残差投影特殊初始化 | 标准差≈预期值±50% |

### 9. TestGenerationStrict - 严格生成验证

| 测试用例 | 描述 | 严格断言 |
|---------|------|---------|
| test_generate_output_validity | 验证生成输出在有效范围 | `0 <= token < vocab_size` |
| test_generate_temperature_effect | 验证温度参数影响 | 不同温度产生不同输出 |
| test_generate_sequence_length | 验证生成序列长度 | 长度精确匹配 |

---

## 测试断言强度对比

### 原有断言（较弱）
```python
assert loss is not None
assert loss.item() > 0
assert not torch.isnan(loss)
```

### 增强断言（严格）
```python
assert torch.allclose(model_loss, manual_loss, atol=1e-6)
assert torch.allclose(att_sums, torch.ones_like(att_sums), atol=1e-5)
assert abs(ratio - 2.0) < 0.1
```

---

## 总结

本测试套件提供了对 minGPT 项目的全面测试覆盖:

- ✅ 数据预处理/Tokenizer 正确性
- ✅ 模型架构前向传播逻辑
- ✅ 损失函数计算正确性
- ✅ 完整训练循环
- ✅ 完整推理管道
- ✅ 梯度检查
- ✅ 权重保存/加载
- ✅ **严格数学验证**（新增）

所有测试使用 Mock 工具避免真正下载模型，确保测试可以在任何环境中快速运行。
