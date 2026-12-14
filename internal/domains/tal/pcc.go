package tal

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"sort"

	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/link"
)

// noteType is the ELF note type of the PCC evidence ("HI" 1).
const noteType = 0x48490001

// Evidence is what pcc-emit packages: the digest of the machine code it
// describes, every function's checked interface, and the module's
// certificate chain — each certificate's content address, in order, and
// the digest of the chain.
type Evidence struct {
	Code       string      `json:"code"`
	Interfaces []Interface `json:"interfaces"`
	Certs      []string    `json:"certificates"`
	Chain      string      `json:"chain"`
}

// NewEvidence assembles the evidence of checked code.
func NewEvidence(md *core.ModuleData, code Code, itfs []Interface) Evidence {
	e := Evidence{Code: hash.Bytes(code.Text).String(), Interfaces: itfs}
	for i := range md.Certificates {
		e.Certs = append(e.Certs, md.Certificates[i].Hash().String())
	}
	sort.Strings(e.Certs)
	if e.Certs == nil {
		e.Certs = []string{}
	}
	var chain bytes.Buffer
	for _, c := range e.Certs {
		chain.WriteString(c)
	}
	e.Chain = hash.Bytes(chain.Bytes()).String()
	return e
}

// Object writes the evidence into the SHT_NOTE section `.note.hilang.pcc`
// (owner "HILANG") of an ELF64 relocatable x86-64 object.
func Object(e Evidence) ([]byte, error) {
	desc, err := json.Marshal(e)
	if err != nil {
		return nil, err
	}
	name := []byte("HILANG\x00")
	var note bytes.Buffer
	binary.Write(&note, binary.LittleEndian, uint32(len(name)))
	binary.Write(&note, binary.LittleEndian, uint32(len(desc)))
	binary.Write(&note, binary.LittleEndian, uint32(noteType))
	note.Write(name)
	for note.Len()%4 != 0 {
		note.WriteByte(0)
	}
	note.Write(desc)
	for note.Len()%4 != 0 {
		note.WriteByte(0)
	}
	o := &link.Object{Name: "pcc.o", Machine: link.EMX86_64}
	o.AddSection(&link.Section{Name: ".note.hilang.pcc", Type: link.SHTNote, Flags: link.SHFAlloc, Data: note.Bytes(), Align: 4})
	return o.Write()
}

// ReadObject reads the evidence back from an object.
func ReadObject(obj []byte) (Evidence, error) {
	o, err := link.Read("pcc.o", obj)
	if err != nil {
		return Evidence{}, err
	}
	i := o.Section(".note.hilang.pcc")
	if i < 0 || o.Sections[i].Type != link.SHTNote {
		return Evidence{}, fmt.Errorf("tal: the object has no PCC note")
	}
	data := o.Sections[i].Data
	if len(data) < 12 {
		return Evidence{}, fmt.Errorf("tal: truncated PCC note")
	}
	le := binary.LittleEndian
	namesz, descsz, typ := le.Uint32(data), le.Uint32(data[4:]), le.Uint32(data[8:])
	at := 12 + (namesz+3)&^3
	const wantName = "HILANG\x00"
	if typ != noteType || namesz != uint32(len(wantName)) || len(data) < 12+int(namesz) || string(data[12:12+namesz]) != wantName || uint64(at)+uint64(descsz) > uint64(len(data)) {
		return Evidence{}, fmt.Errorf("tal: foreign or malformed PCC note")
	}
	var e Evidence
	if err := json.Unmarshal(data[at:at+descsz], &e); err != nil {
		return Evidence{}, fmt.Errorf("tal: PCC note: %w", err)
	}
	return e, nil
}

// Validate checks evidence read back from an object against the module
// and its code: the code digest is the code's, the certificate chain the
// module's, and checking the code again yields the same interfaces.
func Validate(e Evidence, md *core.ModuleData, code Code) error {
	want := NewEvidence(md, code, nil)
	if e.Code != want.Code {
		return fmt.Errorf("tal: the PCC evidence describes other code")
	}
	if e.Chain != want.Chain || len(e.Certs) != len(want.Certs) {
		return fmt.Errorf("tal: the PCC certificate chain is not the module's")
	}
	itfs, err := Check(code)
	if err != nil {
		return err
	}
	if !Same(itfs, e.Interfaces) {
		return fmt.Errorf("tal: the code does not check against the interfaces in the PCC note")
	}
	return nil
}
