package ctxmgr

import (
	"fmt"
	"strings"
)

const (
	// DefaultMaxToolOutputChars 是单个工具输出送入模型前的默认字符上限。
	DefaultMaxToolOutputChars = 8000

	defaultMaxMatchedLineChars = 200
	defaultMaxMatchedLines     = 20
)

var defaultTruncateKeywords = []string{
	"error",
	"fail",
	"panic",
	"fatal",
	"exception",
}

// TruncateOptions 控制超长工具输出的截断策略。
type TruncateOptions struct {
	MaxChars            int
	Keywords            []string
	MaxMatchedLineChars int
	MaxMatchedLines     int
}

func (o TruncateOptions) normalize() TruncateOptions {
	if o.MaxChars <= 0 {
		o.MaxChars = DefaultMaxToolOutputChars
	}
	if len(o.Keywords) == 0 {
		o.Keywords = defaultTruncateKeywords
	}
	if o.MaxMatchedLineChars <= 0 {
		o.MaxMatchedLineChars = defaultMaxMatchedLineChars
	}
	if o.MaxMatchedLines <= 0 {
		o.MaxMatchedLines = defaultMaxMatchedLines
	}
	return o
}

// TruncateToolOutput 将超过上限的工具输出截断为「头 + 关键词命中行 + 尾」的结构化 XML 区块。
// 所有长度统计均按 Unicode 字符（rune）计算，避免截断中文等多字节字符时产生乱码。
func TruncateToolOutput(raw string, opts TruncateOptions) string {
	opts = opts.normalize()

	runes := []rune(raw)
	totalChars := len(runes)
	if totalChars <= opts.MaxChars {
		return raw
	}

	// 预算极小时无法容纳 XML 结构包裹，直接降级为简单前缀截断。
	const minStructuredChars = 160
	if opts.MaxChars < minStructuredChars {
		return sliceRunes(runes, 0, opts.MaxChars)
	}

	// 先为 XML 标签和元信息预留足够空间，保证最终输出严格不超过 opts.MaxChars。
	const wrapperReserve = 180
	contentBudget := opts.MaxChars - wrapperReserve
	if contentBudget < 30 {
		return sliceRunes(runes, 0, opts.MaxChars)
	}

	// 初步预算分配：头 40%、尾 40%、关键词命中行最多 20%。
	headBudget := contentBudget * 40 / 100
	tailBudget := contentBudget * 40 / 100
	matchBudget := contentBudget - headBudget - tailBudget

	// 仅在中间被省略的区域内抽取关键词行，避免与头尾重复。
	midStart := headBudget
	midEnd := totalChars - tailBudget
	var matchedBlock string
	if midEnd > midStart && matchBudget > 0 {
		middle := string(runes[midStart:midEnd])
		matchedBlock = extractMatchedLines(middle, opts.Keywords, opts.MaxMatchedLines, opts.MaxMatchedLineChars, matchBudget)
	}

	// 未命中任何关键词时，将中间预算均匀回补给头尾，不浪费上下文空间。
	if matchedBlock == "" {
		headBudget = contentBudget / 2
		tailBudget = contentBudget - headBudget
	}

	head := string(runes[:headBudget])
	tail := string(runes[totalChars-tailBudget:])
	shownChars := len([]rune(head)) + len([]rune(matchedBlock)) + len([]rune(tail))
	omittedChars := totalChars - shownChars
	if omittedChars < 0 {
		omittedChars = 0
	}

	var b strings.Builder
	fmt.Fprintf(&b, "<tool_output truncated=\"true\" total_chars=\"%d\" shown_chars=\"%d\" omitted_chars=\"%d\">\n",
		totalChars, shownChars, omittedChars)
	b.WriteString("<head>\n")
	b.WriteString(head)
	b.WriteString("\n</head>\n")
	if matchedBlock != "" {
		b.WriteString("<matched_lines>\n")
		b.WriteString(matchedBlock)
		b.WriteString("\n</matched_lines>\n")
	}
	b.WriteString("<tail>\n")
	b.WriteString(tail)
	b.WriteString("\n</tail>\n")
	b.WriteString("</tool_output>")

	out := b.String()
	// 最终硬上限兜底，确保极端情况下也绝不突破 opts.MaxChars。
	outRunes := []rune(out)
	if len(outRunes) > opts.MaxChars {
		return string(outRunes[:opts.MaxChars])
	}
	return out
}

func extractMatchedLines(middle string, keywords []string, maxLines, maxLineChars, maxTotalChars int) string {
	lowerKeywords := make([]string, 0, len(keywords))
	for _, kw := range keywords {
		kw = strings.ToLower(strings.TrimSpace(kw))
		if kw != "" {
			lowerKeywords = append(lowerKeywords, kw)
		}
	}
	if len(lowerKeywords) == 0 {
		return ""
	}

	lines := strings.Split(middle, "\n")
	var selected []string
	usedChars := 0

	for _, line := range lines {
		if len(selected) >= maxLines {
			break
		}
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			continue
		}
		lower := strings.ToLower(trimmed)
		if !containsAny(lower, lowerKeywords) {
			continue
		}

		// 单行长度上限：防止压缩成一行的超大 JSON/JS 击穿截断预算。
		lineRunes := []rune(trimmed)
		if len(lineRunes) > maxLineChars {
			if maxLineChars > 3 {
				trimmed = string(lineRunes[:maxLineChars-3]) + "..."
			} else {
				trimmed = string(lineRunes[:maxLineChars])
			}
		}

		lineLen := len([]rune(trimmed))
		sepLen := 0
		if len(selected) > 0 {
			sepLen = 1 // "\n"
		}
		if usedChars+sepLen+lineLen > maxTotalChars {
			break
		}

		selected = append(selected, trimmed)
		usedChars += sepLen + lineLen
	}

	return strings.Join(selected, "\n")
}

func containsAny(s string, keywords []string) bool {
	for _, kw := range keywords {
		if strings.Contains(s, kw) {
			return true
		}
	}
	return false
}

func sliceRunes(r []rune, start, end int) string {
	if start < 0 {
		start = 0
	}
	if end > len(r) {
		end = len(r)
	}
	if start >= end {
		return ""
	}
	return string(r[start:end])
}
