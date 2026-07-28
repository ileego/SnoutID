// Package main - SnoutID 狗鼻纹识别系统 Go API 服务
//
// 本服务作为前端与 Python 推理服务之间的中间层，负责：
//  1. 接收前端 HTTP 请求（上传图片、比对等）
//  2. 将请求转发给 Python 推理微服务 (inference_server.py)
//  3. 返回推理结果给前端
//
// 架构说明：
//
//	前端 (HTML)  →  Go Fiber API  →  Python 推理服务 (Flask)  →  深度学习模型 (PyTorch)
//
// 使用方式：
//
//	go run main.go   # 启动服务
//	默认端口：8001（可通过 PORT 环境变量修改）
//
// SnoutID - 基于深度学习的犬类鼻纹识别系统
package main

import (
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"time"

	"github.com/gofiber/fiber/v2"
	"github.com/gofiber/fiber/v2/middleware/cors"
	"github.com/gofiber/fiber/v2/middleware/logger"
	"github.com/gofiber/fiber/v2/middleware/recover"
)

// ==================== 常量定义 ====================

const (
	// inferenceServiceURL - Python 推理服务的地址
	// Go API 会将所有推理请求转发到此地址
	inferenceServiceURL = "http://localhost:8000"

	// defaultThreshold - 默认的相似度阈值
	// 当相似度 >= 此阈值时，判定为"同一只狗"
	// 该值基于评估结果（FAR≈0.001时的TAR=0.7568）
	defaultThreshold = 0.36

	// uploadDir - 临时上传文件存储目录
	// 用户上传的图片会临时保存到此目录，推理完成后自动删除
	uploadDir = "./uploads"
)

// ==================== 主入口 ====================

// main 函数 - 初始化并启动 Go Fiber API 服务
//
// 流程：
//  1. 创建 Fiber 应用实例（设置请求体大小限制为 50MB）
//  2. 添加中间件（CORS、日志、异常恢复）
//  3. 创建上传目录
//  4. 注册静态文件服务（前端页面）
//  5. 注册 API 路由
//  6. 启动 HTTP 服务
func main() {
	// 创建 Fiber 应用，BodyLimit 限制上传文件大小
	app := fiber.New(fiber.Config{
		BodyLimit: 50 * 1024 * 1024, // 50MB，足够高清鼻纹图片
	})

	// 添加中间件
	app.Use(cors.New())    // 跨域资源共享，允许前端页面跨域调用
	app.Use(logger.New())  // 请求日志，方便调试和监控
	app.Use(recover.New()) // 异常恢复，防止服务因 panic 崩溃

	// 创建上传目录（如果不存在）
	os.MkdirAll(uploadDir, 0755)

	// 注册静态文件服务
	// 访问 http://localhost:8001/ 会返回 public/index.html
	app.Static("/", "./public")

	// 创建 API 路由组，所有接口以 /api 开头
	api := app.Group("/api")

	// ========== 路由注册 ==========

	// 健康检查接口 - 检查 Go API 和推理服务的连接状态
	api.Get("/health", healthCheck)

	// 特征提取接口 - 上传单张图片，返回其特征向量（embedding）
	api.Post("/embedding", getEmbedding)

	// 图片比对接口（传路径模式）- 传入服务器上已有的图片路径进行比对
	api.Post("/compare", compareImages)

	// 图片比对接口（上传模式）- 直接上传两张图片进行比对
	api.Post("/compare-upload", compareUploadImages)

	// 配置接口 - 返回系统配置信息（阈值、可用模型等）
	api.Get("/config", getConfig)

	// ========== 启动服务 ==========

	// 读取端口配置，支持通过环境变量 PORT 指定端口
	port := os.Getenv("PORT")
	if port == "" {
		port = "8001" // 默认端口
	}

	log.Printf("SnoutID 服务启动在 http://localhost:%s", port)
	log.Printf("推理服务地址: %s", inferenceServiceURL)
	log.Fatal(app.Listen(":" + port))
}

// ==================== API 处理函数 ====================

// healthCheck - 健康检查接口
//
// 功能：检查 Go API 服务与 Python 推理服务的连接状态
// 调用推理服务的 /health 接口，如果连通则返回 ok
//
// 返回 JSON：
//
//	{
//	  "status": "ok",
//	  "service": "pet-nose-api",
//	  "inference": {
//	    "connected": true,
//	    "url": "http://localhost:8000"
//	  },
//	  "timestamp": "2024-07-28T15:00:00+08:00"
//	}
func healthCheck(c *fiber.Ctx) error {
	// 创建带超时的 HTTP 客户端（2秒）
	client := &http.Client{Timeout: 2 * time.Second}

	// 调用推理服务的健康检查接口
	resp, err := client.Get(inferenceServiceURL + "/health")
	if err != nil {
		// 推理服务不可达
		return c.JSON(fiber.Map{
			"status":  "error",
			"message": "推理服务未连接",
			"error":   err.Error(),
		})
	}
	defer resp.Body.Close()

	// 返回健康状态
	return c.JSON(fiber.Map{
		"status":  "ok",
		"service": "SnoutID API",
		"inference": fiber.Map{
			"connected": resp.StatusCode == 200,
			"url":       inferenceServiceURL,
		},
		"timestamp": time.Now().Format(time.RFC3339),
	})
}

// getEmbedding - 特征提取接口
//
// 功能：接收用户上传的单张图片，提取并返回其特征向量
//
// 请求参数（multipart/form-data）：
//   - image: 图片文件（必填）
//   - model: 模型名称，可选值 "resnet50" 或 "mobilenet"，默认 "resnet50"
//
// 返回 JSON：
//
//	{
//	  "embedding": [0.123, -0.456, ...],  // 512维特征向量
//	  "dimension": 512,
//	  "model": "resnet50"
//	}
func getEmbedding(c *fiber.Ctx) error {
	// 获取上传的图片文件
	fileHeader, err := c.FormFile("image")
	if err != nil {
		return c.Status(400).JSON(fiber.Map{
			"error": "请上传图片文件",
		})
	}

	// 生成临时文件路径（使用纳秒时间戳避免冲突）
	tempPath := filepath.Join(uploadDir, fmt.Sprintf("emb_%d_%s", time.Now().UnixNano(), fileHeader.Filename))

	// 保存上传的文件到临时目录
	if err := c.SaveFile(fileHeader, tempPath); err != nil {
		return c.Status(500).JSON(fiber.Map{
			"error": "保存临时文件失败",
		})
	}

	// 获取绝对路径（Python 推理服务在不同工作目录，需要绝对路径）
	absPath, _ := filepath.Abs(tempPath)
	defer os.Remove(absPath)

	// 获取模型名称参数
	model := c.FormValue("model", "resnet50")

	// 调用推理服务进行特征提取
	result, err := callInference("/embedding", map[string]string{
		"image_path": absPath,
		"model":      model,
	})
	if err != nil {
		return c.Status(500).JSON(fiber.Map{
			"error":  "推理服务调用失败",
			"detail": err.Error(),
		})
	}

	return c.JSON(result)
}

// compareImages - 图片比对接口（传路径模式）
//
// 功能：传入服务器上已有的两张图片的路径，判断是否为同一只狗
// 适用于后端服务直接引用服务器本地文件的场景
//
// 请求参数（JSON）：
//
//	{
//	  "image_path1": "/path/to/dog1.jpg",  // 第一张图片路径（必填）
//	  "image_path2": "/path/to/dog2.jpg",  // 第二张图片路径（必填）
//	  "threshold": 0.36,                    // 相似度阈值（可选，默认0.36）
//	  "model": "resnet50"                   // 模型名称（可选）
//	}
//
// 返回 JSON：
//
//	{
//	  "similarity": 0.9472,    // 相似度分数（-1到1，越接近1越相似）
//	  "threshold": 0.36,       // 使用的阈值
//	  "is_same": true,         // 是否为同一只狗
//	  "model": "resnet50",     // 使用的模型
//	  "embedding_dim": 512     // 特征向量维度
//	}
func compareImages(c *fiber.Ctx) error {
	// 解析 JSON 请求体
	var req CompareRequest
	if err := c.BodyParser(&req); err != nil {
		return c.Status(400).JSON(fiber.Map{
			"error": "请求参数解析失败",
		})
	}

	// 参数校验
	if req.ImagePath1 == "" || req.ImagePath2 == "" {
		return c.Status(400).JSON(fiber.Map{
			"error": "需要提供 image_path1 和 image_path2",
		})
	}

	// 设置默认阈值
	threshold := req.Threshold
	if threshold == 0 {
		threshold = defaultThreshold
	}

	// 设置默认模型
	model := req.Model
	if model == "" {
		model = "resnet50"
	}

	// 调用推理服务进行比对
	result, err := callInference("/compare", map[string]string{
		"image_path1": req.ImagePath1,
		"image_path2": req.ImagePath2,
		"threshold":   fmt.Sprintf("%f", threshold),
		"model":       model,
	})
	if err != nil {
		return c.Status(500).JSON(fiber.Map{
			"error":  "推理服务调用失败",
			"detail": err.Error(),
		})
	}

	return c.JSON(result)
}

// compareUploadImages - 图片比对接口（上传模式）
//
// 功能：接收用户上传的两张图片，直接进行比对
// 适用于前端页面直接上传图片的场景（测试页面使用此接口）
//
// 请求参数（multipart/form-data）：
//   - image1: 第一张图片文件（必填）
//   - image2: 第二张图片文件（必填）
//   - threshold: 相似度阈值（可选，默认0.36）
//   - model: 模型名称（可选，默认"resnet50"）
//
// 返回 JSON：同 compareImages 接口
func compareUploadImages(c *fiber.Ctx) error {
	// 获取两张上传的图片文件
	file1, err1 := c.FormFile("image1")
	file2, err2 := c.FormFile("image2")

	if err1 != nil || err2 != nil {
		return c.Status(400).JSON(fiber.Map{
			"error": "需要上传两张图片 (image1, image2)",
		})
	}

	// 生成临时文件路径
	path1 := filepath.Join(uploadDir, fmt.Sprintf("cmp1_%d_%s", time.Now().UnixNano(), file1.Filename))
	path2 := filepath.Join(uploadDir, fmt.Sprintf("cmp2_%d_%s", time.Now().UnixNano(), file2.Filename))

	// 保存第一张图片
	if err := c.SaveFile(file1, path1); err != nil {
		return c.Status(500).JSON(fiber.Map{"error": "保存图片1失败"})
	}

	// 保存第二张图片（如果失败，删除已保存的第一张）
	if err := c.SaveFile(file2, path2); err != nil {
		os.Remove(path1)
		return c.Status(500).JSON(fiber.Map{"error": "保存图片2失败"})
	}

	// 获取绝对路径（Python 推理服务在不同工作目录，需要绝对路径）
	absPath1, _ := filepath.Abs(path1)
	absPath2, _ := filepath.Abs(path2)

	// 函数退出时自动清理临时文件
	defer os.Remove(absPath1)
	defer os.Remove(absPath2)

	// 解析阈值参数
	threshold := defaultThreshold
	if t := c.FormValue("threshold"); t != "" {
		fmt.Sscanf(t, "%f", &threshold)
	}

	// 获取模型名称
	model := c.FormValue("model", "resnet50")

	// 调用推理服务进行比对
	result, err := callInference("/compare", map[string]string{
		"image_path1": absPath1,
		"image_path2": absPath2,
		"threshold":   fmt.Sprintf("%f", threshold),
		"model":       model,
	})
	if err != nil {
		return c.Status(500).JSON(fiber.Map{
			"error":  "推理服务调用失败",
			"detail": err.Error(),
		})
	}

	return c.JSON(result)
}

// getConfig - 配置接口
//
// 功能：返回系统的配置信息，供前端动态展示
//
// 返回 JSON：
//
//	{
//	  "default_threshold": 0.36,
//	  "available_models": ["resnet50", "mobilenet"],
//	  "inference_url": "http://localhost:8000",
//	  "max_upload_size": "50MB"
//	}
func getConfig(c *fiber.Ctx) error {
	return c.JSON(fiber.Map{
		"default_threshold": defaultThreshold,
		"available_models":  []string{"resnet50", "mobilenet"},
		"inference_url":     inferenceServiceURL,
		"max_upload_size":   "50MB",
	})
}

// ==================== 数据结构 ====================

// CompareRequest - 图片比对请求的 JSON 结构
// 用于 compareImages 接口的请求体解析
type CompareRequest struct {
	ImagePath1 string  `json:"image_path1"` // 第一张图片的服务器路径
	ImagePath2 string  `json:"image_path2"` // 第二张图片的服务器路径
	Threshold  float64 `json:"threshold"`   // 相似度阈值
	Model      string  `json:"model"`       // 使用的模型名称
}

// ==================== 内部工具函数 ====================

// callInference - 调用 Python 推理服务的通用函数
//
// 功能：封装向推理服务发送 HTTP POST 请求的逻辑
// 所有需要调用推理服务的接口都通过此函数进行通信
//
// 参数：
//   - endpoint: 推理服务的端点路径（如 "/compare", "/embedding"）
//   - params:   请求参数的键值对
//
// 返回：
//   - map[string]interface{}: 推理服务返回的 JSON 数据
//   - error: 调用失败时的错误信息
//
// 流程：
//  1. 将参数编码为表单数据
//  2. 发送 POST 请求到推理服务
//  3. 检查响应状态码
//  4. 解析 JSON 响应并返回
func callInference(endpoint string, params map[string]string) (map[string]interface{}, error) {
	// 构造表单数据
	formData := url.Values{}
	for k, v := range params {
		formData.Set(k, v)
	}

	// 创建带超时的 HTTP 客户端（60秒，因为模型推理可能较慢）
	client := &http.Client{Timeout: 60 * time.Second}

	// 发送请求到推理服务
	resp, err := client.PostForm(inferenceServiceURL+endpoint, formData)
	if err != nil {
		return nil, fmt.Errorf("请求推理服务失败: %w", err)
	}
	defer resp.Body.Close()

	// 读取响应体
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("读取响应失败: %w", err)
	}

	// 检查响应状态码
	if resp.StatusCode >= 400 {
		return nil, fmt.Errorf("推理服务错误: %s", string(body))
	}

	// 解析 JSON 响应
	var result map[string]interface{}
	if err := json.Unmarshal(body, &result); err != nil {
		return nil, fmt.Errorf("解析响应失败: %w", err)
	}

	return result, nil
}
