package session

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/0x6c6868/my-harness/internal/loop"
)

type Store struct{ Dir string }

var validID = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,128}$`)

func (store Store) check(id string) error {
	if !validID.MatchString(id) {
		return fmt.Errorf("invalid session ID %q", id)
	}
	if strings.TrimSpace(store.Dir) == "" {
		return fmt.Errorf("session directory is required")
	}
	return nil
}

func (s *Session) validate(id string) error {
	if s.Version != version || s.ID != id {
		return fmt.Errorf("session %q: unexpected version %d or ID %q", id, s.Version, s.ID)
	}
	if err := s.validateHistory(); err != nil {
		return err
	}
	validStatus := s.Status == loop.StopCompleted || s.Status == loop.StopMaxSteps || s.Status == loop.StopRepeatedFailure
	if s.TurnCount < 1 || len(s.Turns) != s.TurnCount || s.Turns[s.TurnCount-1].Status != s.Status || !validStatus {
		return fmt.Errorf("invalid session turns or status")
	}
	if strings.TrimSpace(s.Model) == "" || !filepath.IsAbs(s.WorkDir) {
		return fmt.Errorf("invalid session model or workdir")
	}
	return nil
}

func (store Store) Load(id string) (*Session, error) {
	if err := store.check(id); err != nil {
		return nil, err
	}
	root, err := os.OpenRoot(store.Dir)
	if err != nil {
		return nil, err
	}
	defer root.Close()
	data, err := root.ReadFile(id + ".json")
	if err != nil {
		return nil, err
	}
	var s Session
	if err = json.Unmarshal(data, &s); err != nil {
		return nil, fmt.Errorf("session %q: invalid JSON: %w", id, err)
	}
	if err = s.validate(id); err != nil {
		return nil, err
	}
	return &s, nil
}

// WriteFileAtomic 在同目录创建临时文件并 Sync/Close 后原子重命名，失败时自动清理临时文件。
func WriteFileAtomic(dir, filename string, data []byte) error {
	if strings.TrimSpace(dir) == "" {
		return fmt.Errorf("directory is required")
	}
	if filename == "" || filename == "." || filename == ".." || filepath.Base(filename) != filename {
		return fmt.Errorf("invalid filename %q", filename)
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	f, err := os.CreateTemp(dir, "."+filename+".*.tmp")
	if err != nil {
		return err
	}
	tmpName := f.Name()
	defer os.Remove(tmpName)

	if _, err = f.Write(data); err == nil {
		err = f.Sync()
	}
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	return os.Rename(tmpName, filepath.Join(dir, filename))
}

func (store Store) save(s *Session) error {
	if err := store.check(s.ID); err != nil {
		return err
	}
	if err := s.validate(s.ID); err != nil {
		return err
	}
	data, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return err
	}
	return WriteFileAtomic(store.Dir, s.ID+".json", append(data, '\n'))
}
